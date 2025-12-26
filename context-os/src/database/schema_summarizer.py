"""
Schema Summarizer for Context-OS.

Uses LLM to generate human-readable descriptions of database schema.
"""

from typing import List, Dict, Optional
import logging

from .models import TableInfo, ForeignKeyInfo, DatabaseContext

logger = logging.getLogger(__name__)


class SchemaSummarizer:
    """Use LLM to understand and summarize database schema."""
    
    SYSTEM_PROMPT = """You are a database schema analyst. 
Given table structures and sample data, provide concise descriptions of:
1. What each table stores
2. Its purpose in the application
3. Key relationships with other tables

Be concise - max 2 sentences per table."""
    
    def __init__(self, llm=None):
        """
        Initialize summarizer.
        
        Args:
            llm: LLM instance with generate() method
        """
        self.llm = llm
    
    def summarize_schema(
        self, 
        tables: List[TableInfo],
        relationships: List[ForeignKeyInfo]
    ) -> Dict[str, str]:
        """
        Generate summaries for all tables.
        
        Returns:
            Dict mapping table name to description
        """
        if not self.llm:
            return self._basic_summaries(tables)
        
        summaries = {}
        
        # Process tables in batches to reduce API calls
        batch_size = 5
        for i in range(0, len(tables), batch_size):
            batch = tables[i:i+batch_size]
            batch_summaries = self._summarize_batch(batch, relationships)
            summaries.update(batch_summaries)
        
        return summaries
    
    def _summarize_batch(
        self, 
        tables: List[TableInfo],
        relationships: List[ForeignKeyInfo]
    ) -> Dict[str, str]:
        """Summarize a batch of tables in one LLM call."""
        # Build prompt
        table_descriptions = []
        for table in tables:
            cols = ", ".join(f"{c.name}({c.data_type})" for c in table.columns[:10])
            
            # Find relationships
            rels = [r for r in relationships 
                    if r.from_table == table.name or r.to_table == table.name]
            rel_str = ""
            if rels:
                rel_str = f"\n  Relationships: " + ", ".join(
                    f"{r.from_table}.{r.from_column} → {r.to_table}.{r.to_column}" 
                    for r in rels[:3]
                )
            
            table_descriptions.append(
                f"Table: {table.name}\n"
                f"  Columns: {cols}\n"
                f"  Rows: ~{table.row_count}{rel_str}"
            )
        
        prompt = f"""{self.SYSTEM_PROMPT}

Tables to analyze:
{chr(10).join(table_descriptions)}

For each table, provide a one-line description of its purpose.
Format: TableName: Description
"""
        
        try:
            response = self.llm.generate(prompt, max_tokens=500)
            return self._parse_summaries(response)
        except Exception as e:
            logger.warning(f"LLM summarization failed: {e}")
            return self._basic_summaries(tables)
    
    def _parse_summaries(self, response: str) -> Dict[str, str]:
        """Parse LLM response into table->description dict."""
        summaries = {}
        for line in response.strip().split('\n'):
            if ':' in line:
                parts = line.split(':', 1)
                if len(parts) == 2:
                    table_name = parts[0].strip()
                    description = parts[1].strip()
                    summaries[table_name] = description
        return summaries
    
    def _basic_summaries(self, tables: List[TableInfo]) -> Dict[str, str]:
        """Generate basic summaries without LLM."""
        summaries = {}
        for table in tables:
            cols = ", ".join(c.name for c in table.columns[:5])
            summaries[table.name] = f"Table with {len(table.columns)} columns: {cols}"
        return summaries
    
    def generate_er_description(
        self, 
        tables: List[TableInfo],
        relationships: List[ForeignKeyInfo]
    ) -> str:
        """Generate overall ER diagram description."""
        if not self.llm:
            return self._basic_er_description(tables, relationships)
        
        # Build relationship map
        rel_lines = [
            f"{r.from_table}.{r.from_column} → {r.to_table}.{r.to_column}"
            for r in relationships[:20]
        ]
        
        table_names = [t.name for t in tables[:20]]
        
        prompt = f"""Analyze this database schema and provide a brief overview:

Tables: {', '.join(table_names)}

Relationships:
{chr(10).join(rel_lines)}

Describe:
1. The overall purpose of this database (1 sentence)
2. The main entity groups (e.g., Users, Orders, Products)
3. Key data flows between entities

Keep it under 150 words."""
        
        try:
            return self.llm.generate(prompt, max_tokens=300)
        except Exception as e:
            logger.warning(f"ER description failed: {e}")
            return self._basic_er_description(tables, relationships)
    
    def _basic_er_description(
        self, 
        tables: List[TableInfo],
        relationships: List[ForeignKeyInfo]
    ) -> str:
        """Generate basic ER description without LLM."""
        lines = [
            f"Database with {len(tables)} tables and {len(relationships)} relationships.",
            "",
            "Tables: " + ", ".join(t.name for t in tables[:15]),
            "",
            "Key relationships:"
        ]
        
        for rel in relationships[:10]:
            lines.append(f"  - {rel.from_table} → {rel.to_table}")
        
        return "\n".join(lines)
