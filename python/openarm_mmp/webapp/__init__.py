"""Local-only OpenArm viewer. Start with python -m openarm_mmp.webapp.server."""


def create_app(port=8785, backend="pose"):
    """Create the local HTTPServer for use as a context manager."""
    from .server import create_app as create_server

    return create_server(port, backend)
