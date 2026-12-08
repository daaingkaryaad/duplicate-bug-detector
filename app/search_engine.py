import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from app.corpus import MODEL_NAME, load_bugs, load_embeddings


TOP_K = 5
CANDIDATE_K = 100
METADATA_WEIGHTS = {"component": 0.12, "product": 0.05, "version": 0.03}


def _terms(text):
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", text.lower())
    return set(words) - ENGLISH_STOP_WORDS


class SearchEngine:
    score_label = "Similarity"

    def _retrieve(self, query_text):
        raise NotImplementedError

    def search(self, title, description="", component="", product="", version=""):
        reranked, _ = self.compare_rankings(title, description, component, product, version)
        return reranked

    def compare_rankings(self, title, description="", component="", product="", version=""):
        query_text = f"{title}. {description}".strip()
        query_terms = _terms(query_text)
        metadata = {
            "component": component.strip().lower(),
            "product": product.strip().lower(),
            "version": version.strip().lower(),
        }
        candidates = []
        for rank, (bug, similarity) in enumerate(self._retrieve(query_text), start=1):
            contributions = {
                field: METADATA_WEIGHTS[field]
                for field, value in metadata.items()
                if value and bug[field] == value
            }
            bonus = sum(contributions.values())
            shared_terms = sorted(
                query_terms & _terms(bug["short_desc"]),
                key=lambda word: (-len(word), word),
            )[:6]
            reasons = [f"same {field}" for field in contributions]
            explanation = [f"{self.score_label}: {similarity:.3f}"]
            if shared_terms:
                explanation.append("Shared terms: " + ", ".join(shared_terms))
            explanation.extend(reasons)

            candidates.append(
                {
                    "id": int(bug["id"]),
                    "summary": bug["short_desc"],
                    "component": bug["component"],
                    "product": bug["product"],
                    "version": bug["version"],
                    "semantic_score": round(similarity, 4),
                    "similarity_rank": rank,
                    "metadata_bonus": round(bonus, 4),
                    "metadata_contributions": contributions,
                    "final_score": round(similarity + bonus, 4),
                    "shared_terms": shared_terms,
                    "reasons": reasons,
                    "explanation": explanation,
                }
            )

        reranked = sorted(candidates, key=lambda item: item["final_score"], reverse=True)
        for rank, candidate in enumerate(reranked, start=1):
            candidate["metadata_rank"] = rank

        return reranked[:TOP_K], candidates[:TOP_K]


class DuplicateSearchEngine(SearchEngine):
    score_label = "Semantic similarity"

    def __init__(self):
        import torch
        from sentence_transformers import SentenceTransformer

        self.bugs = load_bugs()
        embeddings = load_embeddings(len(self.bugs)).astype("float32", copy=False)
        self.corpus_embeddings = torch.from_numpy(embeddings)
        self.model = SentenceTransformer(MODEL_NAME)

    def _retrieve(self, query_text):
        import torch
        from sentence_transformers import util

        embedding = self.model.encode(
            [query_text], normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32", copy=False)
        vector = torch.from_numpy(embedding)
        hits = util.semantic_search(
            vector,
            self.corpus_embeddings,
            top_k=CANDIDATE_K,
            corpus_chunk_size=100_000,
            score_function=util.dot_score,
        )[0]
        return [(self.bugs.iloc[hit["corpus_id"]], float(hit["score"])) for hit in hits]
