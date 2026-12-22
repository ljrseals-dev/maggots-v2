class MaggotsError(Exception):
    """Base class for errors Maggots raises on purpose."""


class NotFound(MaggotsError, KeyError):
    def __str__(self) -> str:
        return str(self.args[0])


class Conflict(MaggotsError):
    """The request is valid but not allowed in the current state."""


class IntegrityError(MaggotsError):
    """Stored data does not match its recorded hash."""


class Cancelled(MaggotsError):
    """A running job observed a cancellation request."""
