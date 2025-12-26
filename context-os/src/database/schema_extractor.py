"""
Schema Extractor for Context-OS.

Extracts database schema information from various database types.
"""

from typing import List, Dict, Optional
import logging

from .models import (
    DatabaseCredentials, 
    DatabaseType, 
    TableInfo, 
    ColumnInfo,
    ForeignKeyInfo,
    IndexInfo
)
from .connector import DatabaseConnector, BaseConnector

logger = logging.getLogger(__name__)


class SchemaExtractor:
    """Extract schema information from databases."""
    
    def __init__(self, connector: DatabaseConnector):
        self.connector = connector
        self.db_type = connector.credentials.db_type
    
    def extract_full_schema(self) -> Dict:
        """Extract complete schema based on database type."""
        if self.db_type == DatabaseType.POSTGRESQL:
            return self._extract_postgresql()
        elif self.db_type == DatabaseType.MYSQL:
            return self._extract_mysql()
        elif self.db_type == DatabaseType.MONGODB:
            return self._extract_mongodb()
        elif self.db_type == DatabaseType.REDIS:
            return self._extract_redis()
        else:
            raise ValueError(f"Unsupported database type: {self.db_type}")
    
    def _extract_postgresql(self) -> Dict:
        """Extract PostgreSQL schema."""
        conn = self.connector.get_connector()
        
        # Get tables
        tables_query = """
            SELECT 
                t.table_name,
                t.table_schema,
                t.table_type,
                pg_stat_user_tables.n_live_tup as row_count
            FROM information_schema.tables t
            LEFT JOIN pg_stat_user_tables 
                ON t.table_name = pg_stat_user_tables.relname
            WHERE t.table_schema NOT IN ('pg_catalog', 'information_schema')
            ORDER BY t.table_name
        """
        tables_data = conn.execute(tables_query)
        
        tables = []
        for t in tables_data:
            # Get columns
            columns_query = """
                SELECT 
                    column_name,
                    data_type,
                    is_nullable,
                    column_default,
                    character_maximum_length
                FROM information_schema.columns
                WHERE table_name = %s AND table_schema = %s
                ORDER BY ordinal_position
            """
            columns_data = conn.execute(columns_query, (t['table_name'], t['table_schema']))
            
            columns = [
                ColumnInfo(
                    name=c['column_name'],
                    data_type=c['data_type'],
                    nullable=c['is_nullable'] == 'YES',
                    default=c['column_default'],
                    max_length=c['character_maximum_length']
                )
                for c in columns_data
            ]
            
            tables.append(TableInfo(
                name=t['table_name'],
                columns=columns,
                row_count=t['row_count'] or 0,
                schema_name=t['table_schema'],
                table_type='view' if 'VIEW' in t['table_type'] else 'table'
            ))
        
        # Get foreign keys
        fk_query = """
            SELECT
                tc.table_name as from_table,
                kcu.column_name as from_column,
                ccu.table_name as to_table,
                ccu.column_name as to_column,
                tc.constraint_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
                ON tc.constraint_name = kcu.constraint_name
            JOIN information_schema.constraint_column_usage ccu
                ON ccu.constraint_name = tc.constraint_name
            WHERE tc.constraint_type = 'FOREIGN KEY'
        """
        fk_data = conn.execute(fk_query)
        
        relationships = [
            ForeignKeyInfo(
                from_table=fk['from_table'],
                from_column=fk['from_column'],
                to_table=fk['to_table'],
                to_column=fk['to_column'],
                constraint_name=fk['constraint_name']
            )
            for fk in fk_data
        ]
        
        # Get indexes
        idx_query = """
            SELECT
                indexname as name,
                tablename as table_name,
                indexdef
            FROM pg_indexes
            WHERE schemaname NOT IN ('pg_catalog', 'information_schema')
        """
        idx_data = conn.execute(idx_query)
        
        indexes = [
            IndexInfo(
                name=idx['name'],
                table=idx['table_name'],
                columns=[],  # Would need to parse indexdef
                is_unique='UNIQUE' in idx['indexdef'],
                is_primary='pkey' in idx['name']
            )
            for idx in idx_data
        ]
        
        return {
            "tables": tables,
            "relationships": relationships,
            "indexes": indexes
        }
    
    def _extract_mysql(self) -> Dict:
        """Extract MySQL schema."""
        conn = self.connector.get_connector()
        database = self.connector.credentials.database
        
        # Get tables
        tables_query = f"""
            SELECT 
                TABLE_NAME as table_name,
                TABLE_TYPE as table_type,
                TABLE_ROWS as row_count
            FROM information_schema.TABLES 
            WHERE TABLE_SCHEMA = '{database}'
        """
        tables_data = conn.execute(tables_query)
        
        tables = []
        for t in tables_data:
            # Get columns
            columns_query = f"""
                SELECT 
                    COLUMN_NAME as column_name,
                    DATA_TYPE as data_type,
                    IS_NULLABLE as is_nullable,
                    COLUMN_DEFAULT as column_default,
                    CHARACTER_MAXIMUM_LENGTH as max_length,
                    COLUMN_KEY as column_key
                FROM information_schema.COLUMNS
                WHERE TABLE_SCHEMA = '{database}' AND TABLE_NAME = '{t["table_name"]}'
                ORDER BY ORDINAL_POSITION
            """
            columns_data = conn.execute(columns_query)
            
            columns = [
                ColumnInfo(
                    name=c['column_name'],
                    data_type=c['data_type'],
                    nullable=c['is_nullable'] == 'YES',
                    default=c['column_default'],
                    max_length=c['max_length'],
                    is_primary_key=c['column_key'] == 'PRI',
                    is_unique=c['column_key'] in ('PRI', 'UNI')
                )
                for c in columns_data
            ]
            
            tables.append(TableInfo(
                name=t['table_name'],
                columns=columns,
                row_count=t['row_count'] or 0,
                table_type='view' if 'VIEW' in t['table_type'] else 'table'
            ))
        
        # Get foreign keys
        fk_query = f"""
            SELECT 
                TABLE_NAME as from_table,
                COLUMN_NAME as from_column,
                REFERENCED_TABLE_NAME as to_table,
                REFERENCED_COLUMN_NAME as to_column,
                CONSTRAINT_NAME as constraint_name
            FROM information_schema.KEY_COLUMN_USAGE
            WHERE TABLE_SCHEMA = '{database}'
            AND REFERENCED_TABLE_NAME IS NOT NULL
        """
        fk_data = conn.execute(fk_query)
        
        relationships = [
            ForeignKeyInfo(**fk) for fk in fk_data
        ]
        
        return {
            "tables": tables,
            "relationships": relationships,
            "indexes": []
        }
    
    def _extract_mongodb(self) -> Dict:
        """Extract MongoDB schema (collections and sample docs)."""
        conn = self.connector.get_connector()
        
        collections = conn.get_collections()
        tables = []
        
        for coll_name in collections:
            try:
                # Get sample documents
                samples = conn.get_sample_documents(coll_name, limit=3)
                
                # Infer schema from samples
                columns = self._infer_mongo_schema(samples)
                
                # Get stats
                stats = conn.get_collection_stats(coll_name)
                
                tables.append(TableInfo(
                    name=coll_name,
                    columns=columns,
                    row_count=stats.get('count', 0),
                    table_type='collection',
                    sample_document=samples[0] if samples else None
                ))
            except Exception as e:
                logger.warning(f"Could not extract schema for {coll_name}: {e}")
        
        return {
            "tables": tables,
            "relationships": [],  # MongoDB doesn't have formal relationships
            "indexes": []
        }
    
    def _infer_mongo_schema(self, documents: List[Dict]) -> List[ColumnInfo]:
        """Infer schema from MongoDB documents."""
        if not documents:
            return []
        
        # Combine keys from all documents
        all_keys = set()
        type_map = {}
        
        for doc in documents:
            for key, value in doc.items():
                all_keys.add(key)
                if key not in type_map:
                    type_map[key] = type(value).__name__
        
        return [
            ColumnInfo(
                name=key,
                data_type=type_map.get(key, "unknown"),
                nullable=True
            )
            for key in sorted(all_keys)
        ]
    
    def _extract_redis(self) -> Dict:
        """Extract Redis schema (key patterns)."""
        conn = self.connector.get_connector()
        
        # Get sample keys
        keys = conn.get_key_patterns("*", limit=100)
        key_types = conn.get_key_types(keys[:50])
        
        # Group by pattern
        patterns = {}
        for key in keys:
            # Extract pattern (remove IDs/numbers)
            import re
            pattern = re.sub(r'\d+', '*', key)
            pattern = re.sub(r'[a-f0-9]{8,}', '*', pattern, flags=re.I)
            
            if pattern not in patterns:
                patterns[pattern] = {
                    "count": 0,
                    "type": key_types.get(key, "unknown"),
                    "example": key
                }
            patterns[pattern]["count"] += 1
        
        # Convert to TableInfo format
        tables = [
            TableInfo(
                name=pattern,
                columns=[
                    ColumnInfo(name="value", data_type=info["type"])
                ],
                row_count=info["count"],
                table_type="key_pattern"
            )
            for pattern, info in patterns.items()
        ]
        
        return {
            "tables": tables,
            "relationships": [],
            "indexes": [],
            "key_patterns": list(patterns.keys())
        }
