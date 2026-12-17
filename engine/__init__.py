"""엔진 패키지. 서버는 engine.interface의 load_engine·Engine·EngineError만 쓴다(분담계획서 4.1)."""
from engine.interface import Engine, EngineError, load_engine

__all__ = ["Engine", "EngineError", "load_engine"]
