"""concept_search: keyword and concept search in classical Arabic corpora, as an MCP server.

The engine is source-agnostic. A *source adapter* turns a corpus (OpenITI, a local folder, ...)
into uniform documents and parsed texts; everything else (Arabic matching, passage building,
the MCP tools) works on those.
"""

__version__ = "0.1.0"
