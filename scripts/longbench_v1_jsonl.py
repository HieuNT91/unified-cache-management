#!/usr/bin/env python3
"""Write the 16 English LongBench v1 tasks of the kvpress layout (Xnhyacinth/LongBench parquet files, one
`<task>/test-*.parquet` per task under DIR) as one JSON line per row, in task order.

    python scripts/longbench_v1_jsonl.py DIR OUT.jsonl   (needs pandas + pyarrow)
"""
import glob
import json
import sys

import numpy as np
import pandas as pd

TASKS = ('narrativeqa', 'qasper', 'multifieldqa_en', 'hotpotqa', '2wikimqa', 'musique', 'gov_report', 'qmsum',
         'multi_news', 'trec', 'triviaqa', 'samsum', 'passage_count', 'passage_retrieval_en', 'lcc', 'repobench-p')

with open(sys.argv[2], 'w') as out:
    for task in TASKS:
        frame = pd.read_parquet(glob.glob(f'{sys.argv[1]}/{task}/*.parquet')[0])
        for row in frame.to_dict('records'):
            row = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in row.items()}
            if row['task'] != task:
                raise ValueError(f'{task} file holds a {row["task"]} row')
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
