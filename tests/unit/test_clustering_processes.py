import multiprocessing as mp
import unittest

import numpy as np

from ai_arr.clustering import search as clustering_search


def _report_worker_embedding():
    embedding = clustering_search._resolve_cluster_embedding(None)
    return embedding.shape, float(embedding.sum())


class TestClusteringProcesses(unittest.TestCase):
    def test_spawned_worker_receives_worker_global_embedding(self):
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(
            processes=1,
            initializer=clustering_search._initialize_cluster_worker,
            initargs=(np.ones((5, 3)),),
        )
        try:
            result = pool.apply_async(_report_worker_embedding)
            shape, total = result.get(timeout=15)
            pool.close()
        except BaseException:
            pool.terminate()
            raise
        finally:
            pool.join()

        self.assertEqual(shape, (5, 3))
        self.assertEqual(total, 15.0)


if __name__ == "__main__":
    unittest.main()
