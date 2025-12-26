"""
Database Models for Context-OS.

Data classes for database credentials, schema info, and context.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any
from enum import Enum
from datetime import datetime
import json


class DatabaseType(Enum):
    """Supported database types."""
    POSTGRESQL = "postgresql"
    MYSQL = "mysql"
    MONGODB = "mongodb"
    REDIS = "redis"
    SQLITE = "sqlite"


@dataclass
class DatabaseCredentials:
    """Database connection credentials."""
    host: str
    port: int
    database: str
    user: str = ""
    password: str = ""
    db_type: DatabaseType = DatabaseType.POSTGRESQL
    
    # Optional settings
    ssl: bool = False
    timeout: int = 10
    
    @classmethod
    def from_env(cls, env_vars: Dict[str, str]) -> Optional["DatabaseCredentials"]:
        """
        Create from environment variables.
        
        Supports multiple naming conventions:
        - DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD
        - POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD
        - MYSQL_HOST, MYSQL_PORT, MYSQL_DATABASE, MYSQL_USER, MYSQL_PASSWORD
        - MONGODB_URI, MONGO_URI
        - REDIS_HOST, REDIS_PORT, REDIS_PASSWORD
        - DATABASE_URL (connection string format)
        """
        # Try DATABASE_URL first (common in many frameworks)
        db_url = env_vars.get("DATABASE_URL") or env_vars.get("DB_URL")
        if db_url:
            return cls._parse_connection_url(db_url)
        
        # Detect DB type and get credentials
        db_type = DatabaseType.POSTGRESQL
        host = None
        port = None
        database = None
        user = None
        password = None
        
        # Check for PostgreSQL variants
        if any(k.startswith("POSTGRES") for k in env_vars.keys()):
            db_type = DatabaseType.POSTGRESQL
            host = env_vars.get("POSTGRES_HOST") or env_vars.get("POSTGRES_SERVER")
            port = env_vars.get("POSTGRES_PORT", "5432")
            database = env_vars.get("POSTGRES_DB") or env_vars.get("POSTGRES_DATABASE")
            user = env_vars.get("POSTGRES_USER")
            password = env_vars.get("POSTGRES_PASSWORD")
        
        # Check for MySQL variants
        elif any(k.startswith("MYSQL") for k in env_vars.keys()):
            db_type = DatabaseType.MYSQL
            host = env_vars.get("MYSQL_HOST") or env_vars.get("MYSQL_SERVER")
            port = env_vars.get("MYSQL_PORT", "3306")
            database = env_vars.get("MYSQL_DATABASE") or env_vars.get("MYSQL_DB")
            user = env_vars.get("MYSQL_USER")
            password = env_vars.get("MYSQL_PASSWORD")
        
        # Check for MongoDB variants
        elif any(k.startswith("MONGO") for k in env_vars.keys()):
            db_type = DatabaseType.MONGODB
            # Try connection URI first
            mongo_uri = env_vars.get("MONGODB_URI") or env_vars.get("MONGO_URI")
            if mongo_uri:
                return cls._parse_connection_url(mongo_uri)
            host = env_vars.get("MONGODB_HOST") or env_vars.get("MONGO_HOST")
            port = env_vars.get("MONGODB_PORT") or env_vars.get("MONGO_PORT", "27017")
            database = env_vars.get("MONGODB_DATABASE") or env_vars.get("MONGO_DB")
            user = env_vars.get("MONGODB_USER") or env_vars.get("MONGO_USER")
            password = env_vars.get("MONGODB_PASSWORD") or env_vars.get("MONGO_PASSWORD")
        
        # Check for Redis variants
        elif any(k.startswith("REDIS") for k in env_vars.keys()):
            db_type = DatabaseType.REDIS
            host = env_vars.get("REDIS_HOST")
            port = env_vars.get("REDIS_PORT", "6379")
            database = env_vars.get("REDIS_DB", "0")
            password = env_vars.get("REDIS_PASSWORD")
        
        # Fallback to generic DB_ prefix
        else:
            db_type_str = env_vars.get("DB_TYPE", "postgresql").lower()
            try:
                db_type = DatabaseType(db_type_str)
            except ValueError:
                db_type = DatabaseType.POSTGRESQL
            
            host = env_vars.get("DB_HOST")
            port = env_vars.get("DB_PORT", "5432")
            database = env_vars.get("DB_NAME") or env_vars.get("DB_DATABASE")
            user = env_vars.get("DB_USER")
            password = env_vars.get("DB_PASSWORD")
        
        if not host:
            return None
        
        return cls(
            host=host,
            port=int(port) if port else 5432,
            database=database or "",
            user=user or "",
            password=password or "",
            db_type=db_type,
            ssl=env_vars.get("DB_SSL", "false").lower() == "true"
        )
    
    @classmethod
    def _parse_connection_url(cls, url: str) -> Optional["DatabaseCredentials"]:
        """
        Parse connection URL like:
        - postgresql://user:pass@host:port/dbname
        - mysql://user:pass@host:port/dbname
        - mongodb://user:pass@host:port/dbname
        - redis://pass@host:port/db
        """
        import re
        
        # Pattern: protocol://user:pass@host:port/database
        pattern = r"(\w+)://(?:([^:]+):([^@]+)@)?([^:/]+)(?::(\d+))?(?:/([^?]+))?"
        match = re.match(pattern, url)
        
        if not match:
            return None
        
        protocol, user, password, host, port, database = match.groups()
        
        # Map protocol to db type
        type_map = {
            "postgresql": DatabaseType.POSTGRESQL,
            "postgres": DatabaseType.POSTGRESQL,
            "mysql": DatabaseType.MYSQL,
            "mongodb": DatabaseType.MONGODB,
            "mongodb+srv": DatabaseType.MONGODB,
            "redis": DatabaseType.REDIS,
        }
        
        db_type = type_map.get(protocol.lower(), DatabaseType.POSTGRESQL)
        
        # Default ports
        default_ports = {
            DatabaseType.POSTGRESQL: 5432,
            DatabaseType.MYSQL: 3306,
            DatabaseType.MONGODB: 27017,
            DatabaseType.REDIS: 6379,
        }
        
        return cls(
            host=host,
            port=int(port) if port else default_ports.get(db_type, 5432),
            database=database or "",
            user=user or "",
            password=password or "",
            db_type=db_type
        )
    
    def to_env_string(self) -> str:
        """Convert to .env format."""
        lines = [
            f"DB_TYPE={self.db_type.value}",
            f"DB_HOST={self.host}",
            f"DB_PORT={self.port}",
            f"DB_NAME={self.database}",
            f"DB_USER={self.user}",
            f"DB_PASSWORD={self.password}",
            f"DB_SSL={str(self.ssl).lower()}"
        ]
        return "\n".join(lines)
    
    def connection_string(self) -> str:
        """Get safe connection string (no password)."""
        return f"{self.db_type.value}://{self.user}@{self.host}:{self.port}/{self.database}"


@dataclass
class ColumnInfo:
    """Information about a database column."""
    name: str
    data_type: str
    nullable: bool = True
    default: Optional[str] = None
    is_primary_key: bool = False
    is_unique: bool = False
    max_length: Optional[int] = None
    
    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ForeignKeyInfo:
    """Foreign key relationship."""
    from_table: str
    from_column: str
    to_table: str
    to_column: str
    constraint_name: str = ""
    
    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class IndexInfo:
    """Index information."""
    name: str
    table: str
    columns: List[str]
    is_unique: bool = False
    is_primary: bool = False
    
    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TableInfo:
    """Information about a database table."""
    name: str
    columns: List[ColumnInfo] = field(default_factory=list)
    row_count: int = 0
    schema_name: str = "public"
    table_type: str = "table"  # table, view, collection
    
    # For MongoDB
    sample_document: Optional[Dict] = None
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "columns": [c.to_dict() for c in self.columns],
            "row_count": self.row_count,
            "schema_name": self.schema_name,
            "table_type": self.table_type,
            "sample_document": self.sample_document
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "TableInfo":
        columns = [ColumnInfo(**c) for c in data.get("columns", [])]
        return cls(
            name=data["name"],
            columns=columns,
            row_count=data.get("row_count", 0),
            schema_name=data.get("schema_name", "public"),
            table_type=data.get("table_type", "table"),
            sample_document=data.get("sample_document")
        )


@dataclass
class DatabaseContext:
    """Full database context for agents."""
    
    # Database info
    db_type: str = ""
    database_name: str = ""
    
    # Schema info
    tables: List[TableInfo] = field(default_factory=list)
    relationships: List[ForeignKeyInfo] = field(default_factory=list)
    indexes: List[IndexInfo] = field(default_factory=list)
    
    # LLM summaries
    table_summaries: Dict[str, str] = field(default_factory=dict)
    er_description: str = ""
    
    # For Redis
    key_patterns: List[str] = field(default_factory=list)
    
    # Cache metadata
    cached_at: str = ""
    
    def to_dict(self) -> dict:
        """Serialize for caching."""
        return {
            "db_type": self.db_type,
            "database_name": self.database_name,
            "tables": [t.to_dict() for t in self.tables],
            "relationships": [r.to_dict() for r in self.relationships],
            "indexes": [i.to_dict() for i in self.indexes],
            "table_summaries": self.table_summaries,
            "er_description": self.er_description,
            "key_patterns": self.key_patterns,
            "cached_at": self.cached_at
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "DatabaseContext":
        """Deserialize from cache."""
        return cls(
            db_type=data.get("db_type", ""),
            database_name=data.get("database_name", ""),
            tables=[TableInfo.from_dict(t) for t in data.get("tables", [])],
            relationships=[ForeignKeyInfo(**r) for r in data.get("relationships", [])],
            indexes=[IndexInfo(**i) for i in data.get("indexes", [])],
            table_summaries=data.get("table_summaries", {}),
            er_description=data.get("er_description", ""),
            key_patterns=data.get("key_patterns", []),
            cached_at=data.get("cached_at", "")
        )
    
    def to_context_string(self, max_tables: int = 20) -> str:
        """Convert to string for LLM context."""
        parts = [
            f"## Database: {self.database_name} ({self.db_type})",
            f"Tables: {len(self.tables)}",
            ""
        ]
        
        # Add table summaries
        for table in self.tables[:max_tables]:
            summary = self.table_summaries.get(table.name, "")
            columns = ", ".join(c.name for c in table.columns[:10])
            parts.append(f"### {table.name}")
            if summary:
                parts.append(f"{summary}")
            parts.append(f"Columns: {columns}")
            parts.append(f"Rows: ~{table.row_count}")
            parts.append("")
        
        # Add relationships
        if self.relationships:
            parts.append("### Relationships")
            for rel in self.relationships[:20]:
                parts.append(f"- {rel.from_table}.{rel.from_column} → {rel.to_table}.{rel.to_column}")
        
        # Add ER description
        if self.er_description:
            parts.append("")
            parts.append("### Schema Overview")
            parts.append(self.er_description)
        
        return "\n".join(parts)
    
    def save_to_file(self, path: str):
        """Save to JSON file."""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def load_from_file(cls, path: str) -> Optional["DatabaseContext"]:
        """Load from JSON file."""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return cls.from_dict(data)
        except (FileNotFoundError, json.JSONDecodeError):
            return None
