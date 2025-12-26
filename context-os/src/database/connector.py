"""
Multi-Database Connector for Context-OS.

Provides unified read-only connection interface for:
- PostgreSQL
- MySQL
- MongoDB
- Redis
"""

from typing import Optional, List, Dict, Any
from abc import ABC, abstractmethod
import logging

from .models import DatabaseCredentials, DatabaseType

logger = logging.getLogger(__name__)


class ConnectionError(Exception):
    """Database connection error."""
    pass


class AuthenticationError(ConnectionError):
    """Authentication failed."""
    pass


class TimeoutError(ConnectionError):
    """Connection timeout."""
    pass


class ReadOnlyViolation(Exception):
    """Attempted write operation on read-only connection."""
    pass


class BaseConnector(ABC):
    """Base class for database connectors."""
    
    def __init__(self, credentials: DatabaseCredentials):
        self.credentials = credentials
        self._connection = None
    
    @abstractmethod
    def connect(self) -> bool:
        """Establish connection. Returns True if successful."""
        pass
    
    @abstractmethod
    def disconnect(self):
        """Close connection."""
        pass
    
    @abstractmethod
    def execute(self, query: str, params: tuple = None) -> List[Dict]:
        """Execute read-only query."""
        pass
    
    @abstractmethod
    def is_connected(self) -> bool:
        """Check if connected."""
        pass


class PostgreSQLConnector(BaseConnector):
    """PostgreSQL connector using psycopg2."""
    
    def connect(self) -> bool:
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor
            
            self._connection = psycopg2.connect(
                host=self.credentials.host,
                port=self.credentials.port,
                database=self.credentials.database,
                user=self.credentials.user,
                password=self.credentials.password,
                connect_timeout=self.credentials.timeout,
                options="-c statement_timeout=30000"  # 30s query timeout
            )
            # Set read-only mode
            self._connection.set_session(readonly=True, autocommit=True)
            logger.info(f"Connected to PostgreSQL: {self.credentials.connection_string()}")
            return True
            
        except ImportError:
            raise ConnectionError("psycopg2 not installed. Run: pip install psycopg2-binary")
        except Exception as e:
            error_msg = str(e).lower()
            if "password" in error_msg or "authentication" in error_msg:
                raise AuthenticationError(f"Authentication failed: {e}")
            elif "timeout" in error_msg or "could not connect" in error_msg:
                raise TimeoutError(f"Connection timeout: {e}")
            else:
                raise ConnectionError(f"PostgreSQL connection failed: {e}")
    
    def disconnect(self):
        if self._connection:
            self._connection.close()
            self._connection = None
    
    def execute(self, query: str, params: tuple = None) -> List[Dict]:
        if not query.strip().upper().startswith("SELECT"):
            raise ReadOnlyViolation("Only SELECT queries allowed")
        
        from psycopg2.extras import RealDictCursor
        with self._connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]
    
    def is_connected(self) -> bool:
        return self._connection is not None and not self._connection.closed


class MySQLConnector(BaseConnector):
    """MySQL connector using mysql-connector-python."""
    
    def connect(self) -> bool:
        try:
            import mysql.connector
            
            self._connection = mysql.connector.connect(
                host=self.credentials.host,
                port=self.credentials.port,
                database=self.credentials.database,
                user=self.credentials.user,
                password=self.credentials.password,
                connection_timeout=self.credentials.timeout,
                autocommit=True
            )
            logger.info(f"Connected to MySQL: {self.credentials.connection_string()}")
            return True
            
        except ImportError:
            raise ConnectionError("mysql-connector-python not installed. Run: pip install mysql-connector-python")
        except Exception as e:
            error_msg = str(e).lower()
            if "access denied" in error_msg:
                raise AuthenticationError(f"Authentication failed: {e}")
            elif "timeout" in error_msg or "can't connect" in error_msg:
                raise TimeoutError(f"Connection timeout: {e}")
            else:
                raise ConnectionError(f"MySQL connection failed: {e}")
    
    def disconnect(self):
        if self._connection:
            self._connection.close()
            self._connection = None
    
    def execute(self, query: str, params: tuple = None) -> List[Dict]:
        if not query.strip().upper().startswith("SELECT"):
            raise ReadOnlyViolation("Only SELECT queries allowed")
        
        cursor = self._connection.cursor(dictionary=True)
        cursor.execute(query, params)
        result = cursor.fetchall()
        cursor.close()
        return result
    
    def is_connected(self) -> bool:
        return self._connection is not None and self._connection.is_connected()


class MongoDBConnector(BaseConnector):
    """MongoDB connector using pymongo."""
    
    def connect(self) -> bool:
        try:
            from pymongo import MongoClient
            from pymongo.errors import ConnectionFailure, OperationFailure
            
            # Build connection string
            if self.credentials.user:
                uri = f"mongodb://{self.credentials.user}:{self.credentials.password}@{self.credentials.host}:{self.credentials.port}/{self.credentials.database}"
            else:
                uri = f"mongodb://{self.credentials.host}:{self.credentials.port}"
            
            self._client = MongoClient(
                uri,
                serverSelectionTimeoutMS=self.credentials.timeout * 1000
            )
            # Test connection
            self._client.admin.command('ping')
            self._connection = self._client[self.credentials.database]
            logger.info(f"Connected to MongoDB: {self.credentials.connection_string()}")
            return True
            
        except ImportError:
            raise ConnectionError("pymongo not installed. Run: pip install pymongo")
        except Exception as e:
            error_msg = str(e).lower()
            if "authentication" in error_msg:
                raise AuthenticationError(f"Authentication failed: {e}")
            elif "timeout" in error_msg or "serverselection" in error_msg:
                raise TimeoutError(f"Connection timeout: {e}")
            else:
                raise ConnectionError(f"MongoDB connection failed: {e}")
    
    def disconnect(self):
        if hasattr(self, '_client') and self._client:
            self._client.close()
            self._client = None
            self._connection = None
    
    def execute(self, query: str, params: tuple = None) -> List[Dict]:
        # For MongoDB, query is collection name
        raise NotImplementedError("Use get_collections() instead")
    
    def get_collections(self) -> List[str]:
        """Get all collection names."""
        return self._connection.list_collection_names()
    
    def get_sample_documents(self, collection: str, limit: int = 5) -> List[Dict]:
        """Get sample documents from collection."""
        return list(self._connection[collection].find().limit(limit))
    
    def get_collection_stats(self, collection: str) -> Dict:
        """Get collection statistics."""
        return self._connection.command("collstats", collection)
    
    def is_connected(self) -> bool:
        try:
            self._client.admin.command('ping')
            return True
        except:
            return False


class RedisConnector(BaseConnector):
    """Redis connector using redis-py."""
    
    def connect(self) -> bool:
        try:
            import redis
            
            self._connection = redis.Redis(
                host=self.credentials.host,
                port=self.credentials.port,
                password=self.credentials.password if self.credentials.password else None,
                db=int(self.credentials.database) if self.credentials.database else 0,
                socket_timeout=self.credentials.timeout,
                decode_responses=True
            )
            # Test connection
            self._connection.ping()
            logger.info(f"Connected to Redis: {self.credentials.connection_string()}")
            return True
            
        except ImportError:
            raise ConnectionError("redis not installed. Run: pip install redis")
        except Exception as e:
            error_msg = str(e).lower()
            if "auth" in error_msg or "noauth" in error_msg:
                raise AuthenticationError(f"Authentication failed: {e}")
            elif "timeout" in error_msg or "connection refused" in error_msg:
                raise TimeoutError(f"Connection timeout: {e}")
            else:
                raise ConnectionError(f"Redis connection failed: {e}")
    
    def disconnect(self):
        if self._connection:
            self._connection.close()
            self._connection = None
    
    def execute(self, query: str, params: tuple = None) -> List[Dict]:
        raise NotImplementedError("Use Redis-specific methods")
    
    def get_key_patterns(self, pattern: str = "*", limit: int = 100) -> List[str]:
        """Scan keys matching pattern."""
        keys = []
        cursor = 0
        while len(keys) < limit:
            cursor, partial_keys = self._connection.scan(cursor, match=pattern, count=100)
            keys.extend(partial_keys)
            if cursor == 0:
                break
        return keys[:limit]
    
    def get_key_types(self, keys: List[str]) -> Dict[str, str]:
        """Get types of keys."""
        types = {}
        for key in keys:
            types[key] = self._connection.type(key)
        return types
    
    def get_key_info(self, key: str) -> Dict:
        """Get info about a key."""
        key_type = self._connection.type(key)
        info = {"type": key_type}
        
        if key_type == "string":
            info["value"] = self._connection.get(key)[:100] if self._connection.get(key) else None
        elif key_type == "hash":
            info["fields"] = list(self._connection.hkeys(key))[:10]
        elif key_type == "list":
            info["length"] = self._connection.llen(key)
        elif key_type == "set":
            info["members"] = list(self._connection.smembers(key))[:10]
        elif key_type == "zset":
            info["length"] = self._connection.zcard(key)
        
        return info
    
    def is_connected(self) -> bool:
        try:
            self._connection.ping()
            return True
        except:
            return False


class DatabaseConnector:
    """Factory for creating database-specific connectors."""
    
    def __init__(self, credentials: DatabaseCredentials):
        self.credentials = credentials
        self._connector: Optional[BaseConnector] = None
    
    def connect(self) -> bool:
        """Connect to database based on type."""
        db_type = self.credentials.db_type
        
        if db_type == DatabaseType.POSTGRESQL:
            self._connector = PostgreSQLConnector(self.credentials)
        elif db_type == DatabaseType.MYSQL:
            self._connector = MySQLConnector(self.credentials)
        elif db_type == DatabaseType.MONGODB:
            self._connector = MongoDBConnector(self.credentials)
        elif db_type == DatabaseType.REDIS:
            self._connector = RedisConnector(self.credentials)
        else:
            raise ConnectionError(f"Unsupported database type: {db_type}")
        
        return self._connector.connect()
    
    def disconnect(self):
        """Disconnect from database."""
        if self._connector:
            self._connector.disconnect()
    
    def get_connector(self) -> BaseConnector:
        """Get the underlying connector."""
        if not self._connector:
            raise ConnectionError("Not connected")
        return self._connector
    
    def is_connected(self) -> bool:
        """Check if connected."""
        return self._connector is not None and self._connector.is_connected()
    
    def __enter__(self):
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
