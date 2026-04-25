import os
import sys
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from neo4j import AsyncGraphDatabase

# Allow running as standalone script: python examples/test/graphiti_search.py
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.Data_store.neo4j import Neo4j_Store

load_dotenv('.env')

GROUP_ID = os.getenv('GRAPH_GROUP_ID', 'base')
TOP_K = int(os.getenv('GRAPH_TOP_K', '8'))

NEO4J_URI = os.getenv('NEO4J_URI', 'bolt://localhost:7687')
NEO4J_USER = os.getenv('NEO4J_USER') or os.getenv('NEO4J_USERNAME', 'neo4j')
NEO4J_PASSWORD = os.getenv('NEO4J_PASSWORD', 'admin123')
NEO4J_DB = os.getenv('NEO4J_DB', 'neo4j')

TEST_QUERIES = [
    'Who taught Amico Sicilian cooking and what did she teach?',
    'What is the relationship between Giovanni, Antonio, and Pietro?',
    'Who owns Bella Vita and where is it located?',
    'How are Pietro and Sofia connected to Il Mare Nostrum?',
    'Which initiative fights food insecurity and how does it work?',
    'Who opened La Dolce Vita and what style of food is highlighted?',
]


def dedupe_keep_order(texts):
    out = []
    seen = set()
    for t in texts:
        txt = (t or '').strip()
        key = txt.lower()
        if txt and key not in seen:
            seen.add(key)
            out.append(txt)
    return out


class GraphitiOnlySearch:
    def __init__(self, group_id: str = 'base', top_k: int = 8):
        self.group_id = group_id
        self.top_k = top_k
        self.store = Neo4j_Store()

    async def setup(self):
        # Keep embedding model consistent with your ingestion setup through proxy.
        os.environ['LITELLM_PROXY_EMBEDDING_MODEL'] = 'nomic-embedding'
        await self.store.init_graphiti()

    async def search(self, query: str):
        hits = await self.store.search_graphiti(
            query=query,
            top_k=self.top_k,
            graph_name=self.group_id,
        )
        texts = [((h.get('payload', {}) or {}).get('page_content', '') or '').strip() for h in hits]
        return dedupe_keep_order(texts)


class GraphitiPlusGraphFulltextSearch:
    def __init__(self, group_id: str = 'base', top_k: int = 8):
        self.group_id = group_id
        self.top_k = top_k
        self.store = Neo4j_Store()
        self.driver = None

    async def setup(self):
        # Keep embedding model consistent with your ingestion setup through proxy.
        os.environ['LITELLM_PROXY_EMBEDDING_MODEL'] = 'nomic-embedding'
        await self.store.init_graphiti()
        self.driver = AsyncGraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    async def close(self):
        if self.driver is not None:
            await self.driver.close()

    async def _graph_fulltext_texts(self, query: str):
        out = []
        async with self.driver.session(database=NEO4J_DB) as session:
            q_nodes = """
            CALL db.index.fulltext.queryNodes('node_name_and_summary', $q, {limit:$k})
            YIELD node, score
            WHERE node.group_id = $g
            RETURN node.summary AS txt
            """
            rows_nodes = await session.run(q_nodes, q=query, k=self.top_k, g=self.group_id)
            out.extend([(r.get('txt') or '').strip() async for r in rows_nodes])

            q_edges = """
            CALL db.index.fulltext.queryRelationships('edge_name_and_fact', $q, {limit:$k})
            YIELD relationship, score
            WHERE relationship.group_id = $g
            RETURN relationship.fact AS txt
            """
            rows_edges = await session.run(q_edges, q=query, k=self.top_k, g=self.group_id)
            out.extend([(r.get('txt') or '').strip() async for r in rows_edges])

        return [t for t in out if t]

    async def search(self, query: str):
        hits = await self.store.search_graphiti(
            query=query,
            top_k=self.top_k,
            graph_name=self.group_id,
        )
        graphiti_texts = [((h.get('payload', {}) or {}).get('page_content', '') or '').strip() for h in hits]

        fulltext_texts = await self._graph_fulltext_texts(query=query)

        return dedupe_keep_order(graphiti_texts + fulltext_texts)


async def run_graphiti_only():
    searcher = GraphitiOnlySearch(group_id=GROUP_ID, top_k=TOP_K)
    await searcher.setup()

    print(f'RUNNER: GraphitiOnlySearch | group_id={GROUP_ID} | top_k={TOP_K}')
    for q in TEST_QUERIES:
        texts = await searcher.search(q)
        print(f'\nQ: {q}')
        print(f'HITS: {len(texts)}')
        for i, t in enumerate(texts[:5], 1):
            print(f'{i}. {t[:220]}')


async def run_graphiti_plus_graph_fulltext():
    searcher = GraphitiPlusGraphFulltextSearch(group_id=GROUP_ID, top_k=TOP_K)
    await searcher.setup()

    try:
        print(f'RUNNER: GraphitiPlusGraphFulltextSearch | group_id={GROUP_ID} | top_k={TOP_K}')
        for q in TEST_QUERIES:
            texts = await searcher.search(q)
            print(f'\nQ: {q}')
            print(f'HITS: {len(texts)}')
            for i, t in enumerate(texts[:5], 1):
                print(f'{i}. {t[:220]}')
    finally:
        await searcher.close()


async def main():
    await run_graphiti_only()
    # await run_graphiti_plus_graph_fulltext()


if __name__ == '__main__':
    asyncio.run(main())
