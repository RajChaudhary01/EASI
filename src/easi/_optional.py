"""Clear errors for packages that only an extra installs."""

from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def needs_extra(package: str, extra: str) -> Iterator[None]:
    """Turn a missing ``package`` into an error that names the ``easi-cv`` extra to install.

    Any other import failure, such as a missing dependency of ``package``, passes unchanged.
    """
    try:
        yield
    except ModuleNotFoundError as error:
        if error.name != package:
            raise
        raise ModuleNotFoundError(
            f'{package} is not installed. Install it with: pip install "easi-cv[{extra}]"',
            name=package,
        ) from error
