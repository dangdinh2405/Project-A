"""
Database Context Module for Context-OS.

Provides database schema extraction and understanding for AI agents.
Supports: PostgreSQL, MySQL, MongoDB, Redis
"""

from .models import (
    DatabaseCredentials,
    TableInfo,
    ColumnInfo,
    ForeignKeyInfo,
    IndexInfo,
    DatabaseContext,
    DatabaseType
)
from .connector import DatabaseConnector
from .schema_extractor import SchemaExtractor
from .schema_summarizer import SchemaSummarizer

__all__ = [
    "DatabaseCredentials",
    "TableInfo",
    "ColumnInfo", 
    "ForeignKeyInfo",
    "IndexInfo",
    "DatabaseContext",
    "DatabaseType",
    "DatabaseConnector",
    "SchemaExtractor",
    "SchemaSummarizer",
]
