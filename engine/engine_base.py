from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator


class EngineBase(ABC):
    @abstractmethod
    async def get_stream(self) -> AsyncGenerator[tuple, None]:
        yield NotImplemented
