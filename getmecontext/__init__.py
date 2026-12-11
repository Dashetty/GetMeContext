"""GetMeContext core.

One document library, two interfaces:

* ``getmecontext.library``  — the persistent PDF corpus and its search index
* ``getmecontext.rag``      — grounded answering with page-level citations
* ``server.mcp_server``     — the MCP server that exposes the library as tools
* ``app.py``                — the Streamlit UI over the same library

Import submodules explicitly (``from getmecontext.library import Library``) so
importing the package stays cheap and free of side effects.
"""

__all__ = ["__version__"]

__version__ = "3.0.0"
