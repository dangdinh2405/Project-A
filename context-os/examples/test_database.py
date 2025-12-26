"""
Test script for Database Context with real codebase and .env credentials.

Usage:
    python test_database.py <codebase_path>
    
Example:
    python test_database.py "e:/my_project"
"""

import sys
from pathlib import Path

# Add paths
EXAMPLES_PATH = Path(__file__).parent
CONTEXT_OS_PATH = EXAMPLES_PATH.parent / "src"
AGENT_PATH = EXAMPLES_PATH.parent.parent / "agent"

sys.path.insert(0, str(CONTEXT_OS_PATH))
sys.path.insert(0, str(AGENT_PATH))

print("=" * 60)
print("Testing get_database_context() with Codebase")
print("=" * 60)


def load_env_file(env_path: Path) -> dict:
    """Load .env file into dict."""
    if not env_path.exists():
        return {}
    
    env_vars = {}
    with open(env_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                env_vars[key.strip()] = value.strip().strip('"').strip("'")
    return env_vars


def main():
    # Get codebase path from args
    if len(sys.argv) < 2:
        print("\n⚠️ Usage: python test_database.py <codebase_path>")
        print("   Example: python test_database.py e:/Project-A")
        
        # Default to current project for testing
        codebase_path = Path(__file__).parent.parent.parent
        print(f"\n   Using default: {codebase_path}")
    else:
        codebase_path = Path(sys.argv[1])
    
    print(f"\n📂 Codebase: {codebase_path}")
    
    # ═══════════════════════════════════════════════════════════════
    # Step 1: Find .env file
    # ═══════════════════════════════════════════════════════════════
    print("\n🔍 Step 1: Looking for .env file...")
    
    env_path = codebase_path / ".env"
    if not env_path.exists():
        # Try context-os .env
        env_path = codebase_path / "context-os" / ".env"
    
    if env_path.exists():
        print(f"   ✅ Found: {env_path}")
        env_vars = load_env_file(env_path)
        
        # Show DB-related vars (without password)
        db_vars = {k: v for k, v in env_vars.items() if k.startswith('DB_')}
        for k, v in db_vars.items():
            if 'PASSWORD' in k:
                print(f"   {k}=****")
            else:
                print(f"   {k}={v}")
    else:
        print(f"   ❌ No .env found at {codebase_path}")
        print("   Please create .env with:")
        print("""
   DB_TYPE=postgresql
   DB_HOST=localhost
   DB_PORT=5432
   DB_NAME=your_database
   DB_USER=your_user
   DB_PASSWORD=your_password
        """)
        return False
    
    # ═══════════════════════════════════════════════════════════════
    # Step 2: Create credentials from .env
    # ═══════════════════════════════════════════════════════════════
    print("\n🔐 Step 2: Creating credentials from .env...")
    
    from database.models import DatabaseCredentials
    
    creds = DatabaseCredentials.from_env(env_vars)
    if not creds:
        print("   ❌ Could not parse DB credentials from .env")
        print("   Make sure DB_HOST is set")
        return False
    
    print(f"   ✅ Credentials: {creds.connection_string()}")
    
    # ═══════════════════════════════════════════════════════════════
    # Step 3: Test connection
    # ═══════════════════════════════════════════════════════════════
    print("\n🔌 Step 3: Testing database connection...")
    
    from database.connector import DatabaseConnector
    
    try:
        connector = DatabaseConnector(creds)
        connector.connect()
        print(f"   ✅ Connected to {creds.db_type.value}")
    except Exception as e:
        print(f"   ❌ Connection failed: {e}")
        return False
    
    # ═══════════════════════════════════════════════════════════════
    # Step 4: Extract schema
    # ═══════════════════════════════════════════════════════════════
    print("\n📊 Step 4: Extracting schema...")
    
    from database.schema_extractor import SchemaExtractor
    
    try:
        extractor = SchemaExtractor(connector)
        schema_data = extractor.extract_full_schema()
        
        tables = schema_data.get("tables", [])
        relationships = schema_data.get("relationships", [])
        
        print(f"   ✅ Found {len(tables)} tables")
        for t in tables[:10]:
            print(f"      - {t.name} ({len(t.columns)} columns, ~{t.row_count} rows)")
        
        if len(tables) > 10:
            print(f"      ... and {len(tables) - 10} more")
        
        print(f"   ✅ Found {len(relationships)} foreign keys")
        for r in relationships[:5]:
            print(f"      - {r.from_table}.{r.from_column} → {r.to_table}.{r.to_column}")
            
    except Exception as e:
        print(f"   ❌ Schema extraction failed: {e}")
        import traceback
        traceback.print_exc()
        connector.disconnect()
        return False
    
    # ═══════════════════════════════════════════════════════════════
    # Step 5: Generate summaries (no LLM)
    # ═══════════════════════════════════════════════════════════════
    print("\n🧠 Step 5: Generating summaries (basic mode, no LLM)...")
    
    from database.schema_summarizer import SchemaSummarizer
    
    summarizer = SchemaSummarizer(llm=None)  # No LLM
    summaries = summarizer.summarize_schema(tables, relationships)
    er_desc = summarizer.generate_er_description(tables, relationships)
    
    print(f"   ✅ Generated {len(summaries)} table summaries")
    print(f"   ER Description preview:")
    for line in er_desc.split('\n')[:5]:
        print(f"      {line}")
    
    # ═══════════════════════════════════════════════════════════════
    # Step 6: Create DatabaseContext
    # ═══════════════════════════════════════════════════════════════
    print("\n📁 Step 6: Creating DatabaseContext...")
    
    from database.models import DatabaseContext
    from datetime import datetime
    
    db_context = DatabaseContext(
        db_type=creds.db_type.value,
        database_name=creds.database,
        tables=tables,
        relationships=relationships,
        indexes=schema_data.get("indexes", []),
        table_summaries=summaries,
        er_description=er_desc,
        cached_at=datetime.now().isoformat()
    )
    
    print(f"   ✅ DatabaseContext created")
    print(f"   Context string length: {len(db_context.to_context_string())} chars")
    
    # ═══════════════════════════════════════════════════════════════
    # Step 7: Save to cache
    # ═══════════════════════════════════════════════════════════════
    print("\n💾 Step 7: Saving to cache...")
    
    cache_dir = codebase_path / ".context-os"
    cache_dir.mkdir(exist_ok=True)
    cache_path = cache_dir / "db_context.json"
    
    db_context.save_to_file(str(cache_path))
    print(f"   ✅ Saved to: {cache_path}")
    
    # ═══════════════════════════════════════════════════════════════
    # Step 8: Load from cache
    # ═══════════════════════════════════════════════════════════════
    print("\n📂 Step 8: Loading from cache...")
    
    loaded = DatabaseContext.load_from_file(str(cache_path))
    print(f"   ✅ Loaded: {loaded.database_name}")
    print(f"   Tables: {len(loaded.tables)}")
    
    # Cleanup
    connector.disconnect()
    
    # ═══════════════════════════════════════════════════════════════
    # Summary
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("✅ All tests passed!")
    print("=" * 60)
    
    print(f"""
Database Context Summary:
- Database: {db_context.database_name} ({db_context.db_type})
- Tables: {len(db_context.tables)}
- Relationships: {len(db_context.relationships)}
- Cached to: {cache_path}

Context preview:
{db_context.to_context_string(max_tables=5)[:500]}...
    """)
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
