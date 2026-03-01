import logging
import sys
from pathlib import Path


def get_logger(
    name: str, log_filename: str, level: int = logging.INFO
) -> logging.Logger:
    """Crea y configura un logger que escribe en un archivo específico y en la consola."""
    logger = logging.getLogger(name)

    # Si el logger ya tiene handlers, no añadimos más para evitar duplicados
    if logger.hasHandlers():
        return logger

    logger.setLevel(level)

    # Crear carpeta de logs si no existe
    Path("logs").mkdir(exist_ok=True)

    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Handler para archivo
    file_handler = logging.FileHandler(Path("logs") / log_filename)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Handler para consola
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger
