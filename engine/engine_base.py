from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator

from models import Bar


class EngineBase(ABC):
    @abstractmethod
    async def get_stream(self) -> AsyncGenerator[Bar, None]:
        yield NotImplemented
