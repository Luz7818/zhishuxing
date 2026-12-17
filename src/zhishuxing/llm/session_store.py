"""会话持久化:SQLite 单文件存储(零第三方依赖)。

把 TransferAssistant 的对话会话(历史 + 需求档案 + 失败记录)落到
`data/runs/sessions.db`,服务重启后按 session_id 恢复 —— 解决「重启即清」
的演示工程硬伤。设计取舍:

- **写穿读缓存**:内存 dict 仍是第一读写层(进程内零开销),落库只在
  handle 末尾与 reset 时发生一次;重启恢复按 session_id 主键单行 `load()`,
  不做整表回填(`load_missing` 仅保留给测试与运维工具);
- **单连接 + 锁**:SQLite 连接随 store 实例持有,写路径全部经
  `threading.Lock` 串行 —— 服务是单实例部署(AGENTS 边界),不追求多进程;
  连接统一 WAL 日志 + busy_timeout(上线三件套,综合路线图 §3.2-1):写不阻塞读、
  进程级锁冲突内部重试 5 秒 —— 锁模型覆盖不了的场景(备份/运维工具并发开库)不再
  立即抛 "database is locked";
- **30 天过期**:`purge_expired()` 在 TransferAssistant 构造(即服务启动)时
  真实调用一次;长驻进程里另在写入路径机会式清理(每 `PURGE_EVERY_N_SAVES`
  次落库触发一次,`save()` 内部顺带执行),过期会话静默删除;`updated_at`
  有索引(上线三件套之一),`DELETE WHERE updated_at < ?` 走索引而非全表扫描
  (深评 §2 指出的第一个补点);
- **profile 存 JSON**:PassengerProfile.to_dict()/from_dict 序列化,
  schema 演进时旧记录解析失败按"无档案"处理,不炸服务。
"""

from __future__ import annotations

import copy
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_TTL_SECONDS = 30 * 24 * 3600  # 30 天
# 写入路径机会式清理的频率:每落库 N 次顺带清一次过期会话(低频摊薄 DELETE 扫描成本)
PURGE_EVERY_N_SAVES = 50
# 上线三件套之 busy_timeout(SQLITE_BUSY 内部重试上限,毫秒):进程级锁冲突
# (备份/运维工具短暂持库)时等待 5 秒而非立即抛 "database is locked"
BUSY_TIMEOUT_MS = 5000


class SessionStore:
    def __init__(self, db_path: Path, ttl_seconds: int = DEFAULT_TTL_SECONDS):
        self.db_path = Path(db_path)
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        # 上线三件套(WAL + busy_timeout + updated_at 索引;综合路线图 §3.2-1 判定
        # 「上线硬前置」,不做就带 SQLITE_BUSY 风险上公网):
        # - journal_mode=WAL:写不阻塞读(读者拿一致性快照),备份/运维工具并发
        #   读库时服务写路径不再互斥等待;WAL 是库文件的持久属性,存量库打开时
        #   原位升级、无需迁移脚本,重设为幂等兜底。伴生的 -wal/-shm 文件与库
        #   同目录,备份须三者同取(或先 checkpoint),见 docs/DEPLOY.md 提示。
        # - busy_timeout=5000:threading.Lock 只覆盖单实例内的并发,这里补的是
        #   锁模型之外的进程级冲突(SQLITE_BUSY)的内部重试窗口。
        self._conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
        self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS sessions (
                   session_id TEXT PRIMARY KEY,
                   updated_at REAL NOT NULL,
                   payload    TEXT NOT NULL
               )"""
        )
        # 上线三件套之 updated_at 索引:purge_expired 的
        # `DELETE WHERE updated_at < ?` 由 SCAN 全表改 SEARCH 走索引,
        # TTL 清理成本随过期条数而非表大小增长(深评 §2 扣分点收口)
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sessions_updated_at ON sessions (updated_at)"
        )
        self._conn.commit()
        self._saves_since_purge = 0
        self._closed = False

    # ------------------------------------------------------------ 读写

    @staticmethod
    def _snapshot_session(session: Dict[str, Any]) -> Dict[str, Any]:
        """为落库生成快照:PassengerProfile 显式转 dict,其余结构深拷贝,防序列化期间被并发改写。"""
        snapshot: Dict[str, Any] = {}
        for key, value in session.items():
            if key == "profile" and value is not None:
                to_dict = getattr(value, "to_dict", None)
                snapshot[key] = to_dict() if callable(to_dict) else copy.deepcopy(value)
            else:
                snapshot[key] = copy.deepcopy(value)
        return snapshot

    def save(self, session_id: str, session: Dict[str, Any]) -> None:
        with self._lock:
            # 锁内快照再显式序列化:不再用 default=str 把对象悄悄存成 repr 字符串
            snapshot = self._snapshot_session(session)
            try:
                payload = json.dumps(snapshot, ensure_ascii=False)
            except (TypeError, ValueError) as exc:
                print(f"[session] 会话载荷无法序列化,已拒绝落库:{type(exc).__name__}")
                raise
            self._conn.execute(
                "INSERT INTO sessions (session_id, updated_at, payload) VALUES (?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET updated_at=excluded.updated_at, "
                "payload=excluded.payload",
                (session_id, time.time(), payload),
            )
            self._conn.commit()
            # 机会式过期清理:启动清理之外,长驻进程里过期会话随写入低频淘汰
            self._saves_since_purge += 1
            if self._saves_since_purge >= PURGE_EVERY_N_SAVES:
                self._saves_since_purge = 0
                try:
                    removed = self._purge_expired_locked()
                except sqlite3.Error as exc:
                    print(f"[session] 机会式过期清理失败(不影响本次落库):{type(exc).__name__}: {exc}")
                else:
                    if removed:
                        print(f"[session] 写入路径清理过期会话 {removed} 条")

    def load(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if not row:
            return None
        try:
            data = json.loads(row[0])
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None

    def load_missing(self, sessions: Dict[str, Dict[str, Any]]) -> None:
        """把库里有、内存里没有的会话回填进内存。

        历史批量回填入口;生产主链路已改走主键 `load()`(PERF-01),本方法保留给
        测试与运维工具使用。
        """
        with self._lock:
            rows = self._conn.execute("SELECT session_id, payload FROM sessions").fetchall()
        for session_id, payload in rows:
            if session_id in sessions:
                continue
            try:
                data = json.loads(payload)
                if isinstance(data, dict):
                    sessions[session_id] = data
            except json.JSONDecodeError:
                continue

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            self._conn.commit()

    def purge_expired(self) -> int:
        """删除超过 TTL 未活跃的会话;返回删除条数(启动时一次+写入路径低频机会式)。"""
        with self._lock:
            return self._purge_expired_locked()

    def _purge_expired_locked(self) -> int:
        """purge 的实现体;调用方必须已持有 self._lock(Lock 不可重入,勿在锁内再走公开方法)。"""
        cutoff = time.time() - self.ttl_seconds
        cur = self._conn.execute(
            "DELETE FROM sessions WHERE updated_at < ?", (cutoff,)
        )
        self._conn.commit()
        return cur.rowcount

    def close(self) -> None:
        """释放 SQLite 连接句柄;幂等,可重复调用。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
