"""
Database connection handlers for multiple database types
"""
from typing import Optional, Dict, Any, List
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from config import settings


class DatabaseConnection:
    """Base class for database connections"""
    
    def __init__(self):
        self.engine: Optional[Engine] = None
        self.connection_string: Optional[str] = None
    
    def connect(self) -> bool:
        """Establish database connection"""
        raise NotImplementedError
    
    def disconnect(self):
        """Close database connection"""
        raise NotImplementedError
    
    def get_tables(self) -> List[str]:
        """Get list of table names"""
        raise NotImplementedError
    
    def get_schema(self, table_name: str) -> Dict[str, Any]:
        """Get schema for a specific table"""
        raise NotImplementedError


class MySQLConnection(DatabaseConnection):
    """MySQL database connection"""
    
    def connect(self) -> bool:
        try:
            self.connection_string = (
                f"mysql+pymysql://{settings.db_user}:{settings.db_password}"
                f"@{settings.db_host}:{settings.db_port or 3306}/{settings.db_name}"
            )
            self.engine = create_engine(self.connection_string, echo=False)
            # Test connection
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as e:
            print(f"MySQL connection error: {e}")
            return False
    
    def disconnect(self):
        if self.engine:
            self.engine.dispose()
    
    def get_tables(self) -> List[str]:
        if not self.engine:
            return []
        inspector = inspect(self.engine)
        return inspector.get_table_names()
    
    def get_schema(self, table_name: str) -> Dict[str, Any]:
        if not self.engine:
            return {}
        inspector = inspect(self.engine)
        columns = inspector.get_columns(table_name)
        pk_constraint = inspector.get_pk_constraint(table_name)
        primary_keys = pk_constraint.get("constrained_columns", []) if pk_constraint else []
        foreign_keys = inspector.get_foreign_keys(table_name)
        
        schema = {
            "table_name": table_name,
            "columns": {},
            "primary_keys": primary_keys,
            "foreign_keys": [
                {
                    "constrained_columns": fk["constrained_columns"],
                    "referred_table": fk["referred_table"],
                    "referred_columns": fk["referred_columns"]
                }
                for fk in foreign_keys
            ]
        }
        
        for col in columns:
            schema["columns"][col["name"]] = {
                "type": str(col["type"]),
                "nullable": col["nullable"],
                "default": col.get("default"),
                "primary_key": col["name"] in primary_keys
            }
        
        return schema


class PostgreSQLConnection(DatabaseConnection):
    """PostgreSQL database connection"""
    
    def connect(self) -> bool:
        try:
            self.connection_string = (
                f"postgresql+psycopg2://{settings.db_user}:{settings.db_password}"
                f"@{settings.db_host}:{settings.db_port or 5432}/{settings.db_name}"
            )
            self.engine = create_engine(self.connection_string, echo=False)
            # Test connection
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as e:
            print(f"PostgreSQL connection error: {e}")
            return False
    
    def disconnect(self):
        if self.engine:
            self.engine.dispose()
    
    def get_tables(self) -> List[str]:
        if not self.engine:
            return []
        inspector = inspect(self.engine)
        return inspector.get_table_names()
    
    def get_schema(self, table_name: str) -> Dict[str, Any]:
        if not self.engine:
            return {}
        inspector = inspect(self.engine)
        columns = inspector.get_columns(table_name)
        pk_constraint = inspector.get_pk_constraint(table_name)
        primary_keys = pk_constraint.get("constrained_columns", []) if pk_constraint else []
        foreign_keys = inspector.get_foreign_keys(table_name)
        
        schema = {
            "table_name": table_name,
            "columns": {},
            "primary_keys": primary_keys,
            "foreign_keys": [
                {
                    "constrained_columns": fk["constrained_columns"],
                    "referred_table": fk["referred_table"],
                    "referred_columns": fk["referred_columns"]
                }
                for fk in foreign_keys
            ]
        }
        
        for col in columns:
            schema["columns"][col["name"]] = {
                "type": str(col["type"]),
                "nullable": col["nullable"],
                "default": col.get("default"),
                "primary_key": col["name"] in primary_keys
            }
        
        return schema


class SQLiteConnection(DatabaseConnection):
    """SQLite database connection"""
    
    def connect(self) -> bool:
        try:
            db_path = settings.sqlite_path or settings.db_name or "database.db"
            self.connection_string = f"sqlite:///{db_path}"
            self.engine = create_engine(self.connection_string, echo=False)
            # Test connection
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as e:
            print(f"SQLite connection error: {e}")
            return False
    
    def disconnect(self):
        if self.engine:
            self.engine.dispose()
    
    def get_tables(self) -> List[str]:
        if not self.engine:
            return []
        inspector = inspect(self.engine)
        return inspector.get_table_names()
    
    def get_schema(self, table_name: str) -> Dict[str, Any]:
        if not self.engine:
            return {}
        inspector = inspect(self.engine)
        columns = inspector.get_columns(table_name)
        pk_constraint = inspector.get_pk_constraint(table_name)
        primary_keys = pk_constraint.get("constrained_columns", []) if pk_constraint else []
        foreign_keys = inspector.get_foreign_keys(table_name)
        
        schema = {
            "table_name": table_name,
            "columns": {},
            "primary_keys": primary_keys,
            "foreign_keys": [
                {
                    "constrained_columns": fk["constrained_columns"],
                    "referred_table": fk["referred_table"],
                    "referred_columns": fk["referred_columns"]
                }
                for fk in foreign_keys
            ]
        }
        
        for col in columns:
            schema["columns"][col["name"]] = {
                "type": str(col["type"]),
                "nullable": col["nullable"],
                "default": col.get("default"),
                "primary_key": col["name"] in primary_keys
            }
        
        return schema


def get_database_connection() -> Optional[DatabaseConnection]:
    """Factory function to get appropriate database connection"""
    db_type = settings.db_type or ""
    db_type = db_type.lower()
    
    if db_type == "mysql":
        return MySQLConnection()
    elif db_type == "postgresql" or db_type == "postgres":
        return PostgreSQLConnection()
    elif db_type == "sqlite":
        return SQLiteConnection()
    else:
        raise ValueError(f"Unsupported database type: {db_type}")

