# 簡易 debug logging 工具
import os, datetime, threading

_DEBUG_ENV_KEY = 'HYBRIDACC_DEBUG'

def is_debug() -> bool:
    return os.environ.get(_DEBUG_ENV_KEY, '0') == '1'

def enable_debug():
    os.environ[_DEBUG_ENV_KEY] = '1'

def disable_debug():
    if _DEBUG_ENV_KEY in os.environ:
        del os.environ[_DEBUG_ENV_KEY]

def debug(msg: str):
    if is_debug():
        ts = datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]
        tid = threading.get_ident()
        print(f"[debug {ts} T{tid}] {msg}")
