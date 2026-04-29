import os
from datetime import datetime, timezone
from typing import Any, Dict, List

from dotenv import load_dotenv
from fastapi import HTTPException
from neo4j import AsyncGraphDatabase

from graphiti_core import Graphiti
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.nodes import EpisodeType ,EpisodicNode
from graphiti_core.utils.maintenance.graph_data_operations import clear_data

load_dotenv()


class Neo4j_Store:
    def __init__(self):
        # Connection + model settings
        self.NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.NEO4J_USER = os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME", "neo4j")
        self.NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "admin123")
        self.NEO4J_DB = os.getenv("NEO4J_DB", "neo4j")

        self.model = os.getenv("LITELLM_PROXY_MODEL", "graph-model")
        self.proxy_api_key = os.getenv("LITELLM_MASTER_KEY")
        self.proxy_base_url = os.getenv("LITELLM_PROXY_BASE_URL", "http://127.0.0.1:4000/v1")
        self.embedding_model = os.getenv("LITELLM_PROXY_EMBEDDING_MODEL", "nomic-embedding")

        llm_config = LLMConfig(
            api_key=self.proxy_api_key,
            model=self.model,
            small_model="phi3:mini",
            base_url=self.proxy_base_url,
            temperature=0,
        )

        embedder_config = OpenAIEmbedderConfig(
            api_key=self.proxy_api_key,
            embedding_model=self.embedding_model,
            embedding_dim=768,
            base_url=self.proxy_base_url,
        )

        self.embedder_client = OpenAIEmbedder(config=embedder_config)
        self.llm_client = OpenAIGenericClient(config=llm_config)
        self.reranker_client = OpenAIRerankerClient(config=llm_config)

        self.graphiti = None

    async def init_graphiti(self):
        self.graphiti = Graphiti(
            uri=self.NEO4J_URI,
            user=self.NEO4J_USER,
            password=self.NEO4J_PASSWORD,
            llm_client=self.llm_client,
            embedder=self.embedder_client,
            cross_encoder=self.reranker_client,
        )

        await self.graphiti.build_indices_and_constraints(delete_existing=False)

    async def upsert_graph_records(self, graph_records: list[dict], saga: str = "base"):
        try:
            if self.graphiti is None:
                await self.init_graphiti()

            upserted = 0
            failed = []
            for i, record in enumerate(graph_records):
                payload = record.get("payload", {})
                chunk_id = record.get("chunk_id") or payload.get("chunk_id")

                page_content = record.get("page_content")
                if page_content is None:
                    page_content = payload.get("page_content")
                if page_content is None:
                    continue


                source = payload.get("source") or ""
                source_basename = payload.get("source_basename") or ""

                try:
                    await self.graphiti.add_episode(
                        name=f"Story_Chunk_{i}",
                        episode_body=page_content,
                        source_description=source,
                        reference_time=datetime.now(timezone.utc),
                        source=EpisodeType.text,
                        group_id=saga,
                        update_communities=False,
                        saga=source_basename or saga,
                        # custom_extraction_instructions=(
                        #     "Return STRICT JSON only. "
                        #     "No markdown fences. No explanations. No extra text."
                        # ),
                    )
                    upserted += 1
                except Exception as e:
                    failed.append({"chunk_index": i, "chunk_id": chunk_id, "error": str(e)})

            return {"group_id": saga, "ingested": upserted, "failed": failed}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Upsert Graph Records Failed : {e}")

    async def delete_group(self, group_id: str = "base"):
        try:
            if self.graphiti is None:
                await self.init_graphiti()

            try:
                await clear_data(self.graphiti.driver, group_ids=[group_id])
                return {"group_id": group_id, "deleted": True}
            except TypeError:
                pass
            except Exception:
                pass

            driver = AsyncGraphDatabase.driver(self.NEO4J_URI, auth=(self.NEO4J_USER, self.NEO4J_PASSWORD))
            try:
                async with driver.session(database=self.NEO4J_DB) as session:
                    await session.run(
                        """
                        MATCH (n)
                        WHERE n.group_id = $group_id
                        DETACH DELETE n
                        """,
                        {"group_id": group_id},
                    )
                return {"group_id": group_id, "deleted": True}
            finally:
                await driver.close()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Graph deletion failed: {e}")

    async def search_graphiti(self, query: str, top_k: int = 10, graph_name: list[str] = "base") -> List[Dict[str, Any]]:
        try:
            if self.graphiti is None:
                await self.init_graphiti()

            results = await self.graphiti.search(
                query=query,
                group_ids=[graph_name],
                num_results=top_k,
            )

            formatted = []

            for i, edge in enumerate(results, 1):
                # formatted.append(f"{i}. [{edge.name}] {edge.fact}  | page={' || '.join((ep.content or '') for ep in await EpisodicNode.get_by_uuids(self.graphiti.driver, list(dict.fromkeys(edge.episodes or []))))}")
                formatted.append(
                    {
                        "rank":i,
                        "relation":edge.name,
                        "fact":edge.fact,
                        "page_content": [ep.content or "" for ep in await EpisodicNode.get_by_uuids(self.graphiti.driver, list(dict.fromkeys(edge.episodes or [])))]
                    }
                )

                # formatted.append(f"{i}. [{edge.name}] {edge.fact} | page={' || '.join((ep.content or '')[:500] for ep in await EpisodicNode.get_by_uuids(self.graphiti.driver, list(dict.fromkeys(edge.episodes or []))))}")

            return formatted
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Graph search_graphiti failed: {e}")



