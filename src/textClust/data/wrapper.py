"""Concrete stream wrappers for loading textClust input data."""

from datetime import datetime
import numpy as np

from textClust.data.stream import Stream
from textClust.data.point import RawPoint
from typing import List, Optional
import json
from tqdm import tqdm


class SocialEDWrapper(Stream):
    """Load a static numpy array from disk as raw points."""

    def __init__(self, file_path: str, max_samples: Optional[int] = None, random_start_seed: Optional[int] = None, verbose: bool = False, **kwargs):
        """Initialize the numpy wrapper.

        Args:
            file_path: Path to an input numpy file.
            max_samples: Maximum number of samples to load. If `None`, load all samples.
            random_start_seed: Seed for random number generation.
            verbose: Whether to show a progress bar while streaming.
        """
        super().__init__(**kwargs)
        self.max_samples = max_samples
        self.file_path = file_path
        self.random_start_seed = random_start_seed
        self.verbose = verbose
    
    def load(self, **kwargs):
        """Return a generator of `RawPoint` records from `file_path`."""
        # Columns: tweet_id, text, event_id, words, filtered_words, entities, user_id, created_at, urls, hashtags, user_mentions
        data = np.load(self.file_path, allow_pickle=True)
        try:
            date_times = np.array([str(s).replace("/", "-") for s in data[:, 7]],dtype="datetime64[s]")
            data_times_sorted = np.argsort(date_times, kind="stable")
            data_sorted = data[data_times_sorted]
            if (data != data_sorted).any():
                print(f"Warning: Data in {self.file_path} is not sorted by timestamp. Sorting now.")
            data = data_sorted
            data[:, 7] = date_times[data_times_sorted]
        except Exception as e:
            print(f"Warning: Could not sort data in {self.file_path} by timestamp. Error: {e}")
        
        _, first_indices = np.unique(data[:, 0], return_index=True)
        if len(first_indices) < len(data):
            print(f"Warning: Duplicate tweetIDs found in {self.file_path}. Later duplicates will be ignored.")
            data = data[np.sort(first_indices)]
        
        start = 0
        end = data.shape[0]
        if self.random_start_seed is not None:
            np.random.seed(self.random_start_seed)
            start = np.random.randint(0, data.shape[0])
        if self.max_samples is not None:
            end = min(start + self.max_samples, data.shape[0])
        data = data[start:end]
        for i in tqdm(range(data.shape[0]), desc="Streaming tweets", unit="tweet", disable=not self.verbose):
            yield RawPoint(text=data[i, 1], timestamp=data[i, 7], text_id=data[i, 0], cluster_id=data[i, 2])
        yield None

class StaticJsonWrapper(Stream):
    """Load newline-delimited JSON records from disk as raw points."""

    def __init__(self, file_path: str, max_samples: Optional[int] = None, random_start_seed: Optional[int] = None, do_check: bool = False, verbose: bool = False, **kwargs):
        """Initialize the JSON wrapper.

        Args:
            file_path: Path to an input JSONL file.
            max_samples: Maximum number of samples to load. If `None`, load all samples.
            random_start_seed: Optional seed for choosing a random starting record.
            do_check: Whether to check the file for duplicate tweet IDs before loading.
            verbose: Whether to show a progress bar while streaming.
            **kwargs: Additional arguments forwarded to the base stream initializer.
        """
        super().__init__(**kwargs)
        self.max_samples = max_samples
        self.file_path = file_path
        self.random_start_seed = random_start_seed
        self.do_check = do_check
        self.verbose = verbose
    
    def load(self, **kwargs):
        """Return a generator of `RawPoint` records from `file_path`."""
        def generator():
            """Yield parsed JSON lines as `RawPoint` objects, then `None`."""
            i = 0
            file_length = sum(1 for _ in open(self.file_path))
            start = 0
            end = None
            if self.random_start_seed is not None:
                np.random.seed(self.random_start_seed)
                start = np.random.randint(0, file_length)
            if self.max_samples is not None:
                end = min(start + self.max_samples, file_length)
            total = (file_length if end is None else end) - start
            with open(self.file_path, "r") as file, \
                    tqdm(total=total, desc="Streaming tweets", unit="tweet", disable=not self.verbose) as bar:
                for l in file:
                    if i < start:
                        i += 1
                        continue
                    if end is not None and i >= end:
                        break
                    i += 1
                    bar.update(1)
                    item = json.loads(l)
                    text = item.get("tweets", None)
                    timestamp = item.get("ts", None)
                    if timestamp is None:
                        timestamp = item.get("timestamp", None)
                    if timestamp is not None:
                        if isinstance(timestamp, str):
                            timestamp = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")
                            timestamp = timestamp.timestamp()
                    id = item.get("tweetID", None)
                    cluster_id = item.get("clusterNo", None)
                    if cluster_id is None:
                        cluster_id = item.get("topic", None)
                    point = RawPoint(text=text, timestamp=timestamp, text_id=id, cluster_id=cluster_id)
                    yield point
            yield None
            
        if self.do_check:
            self._check()
        return generator()
    
    def _check(self):
        """Check if tweetIDs are unique"""
        tweet_ids = set()
        with open(self.file_path, "r") as file:
            for l in file:
                item = json.loads(l)
                text_id = item.get("tweetID", None)
                if text_id is not None:
                    if text_id in tweet_ids:
                        raise ValueError(f"Duplicate tweetID found: {text_id}")
                    tweet_ids.add(text_id)