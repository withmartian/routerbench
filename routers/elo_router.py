from typing import List, Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from embedding.cache import EmbeddingCache
from routers.abstract_router import (AbstractRouter, get_completion_token_cost,
                                     get_model_request_cost,
                                     get_prompt_token_cost,
                                     get_tokens_for_response)

class Elorouter(AbstractRouter):
    def __init__(
        self,
        embedding_model: str,
        cache_url: Optional[str] = None,
        cache: Optional[EmbeddingCache] = None,
        train_file: pd.DataFrame | str = "data_path.pkl",
        n_neighbors: int = 50,
        distance_metric: str = "cosine",
        leaf_size: int = 30,
        models_to_route: list[str] = (" ",),
        **kwargs,
    ) -> None:
        self.models_to_route = models_to_route
        from sklearn.neighbors import NearestNeighbors

        if isinstance(train_file, str):
            self.train_data = pd.read_pickle(train_file)
        else:
            self.train_data = train_file

        # Call the embedding cache to get the embeddings
        if cache is not None:
            self.cache = cache
        else:
            self.cache = EmbeddingCache(cache_url)
        self.embedding_model = embedding_model
        embeddings_to_fit = self.cache.batch_get_embedding(
            tuple(self.train_data.prompt.values.tolist()), self.embedding_model
        )
        self.average_response_length = (
            self.calculate_average_response_length_per_model()
        )