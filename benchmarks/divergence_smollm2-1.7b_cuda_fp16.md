# Where plain and CUDA-graph decoding part: smollm2-1.7b

96 greedy tokens per prompt, cuda, float16.

| Prompt | First different token | Plain picks | Graph picks | Gap there | Median gap | Plain = full recompute |
| --- | --- | --- | --- | --- | --- | --- |
| Explain what a hash table is. | 55 of 96 | ' it' | ' a' | 0.016 | 4.16 | True |
| Write a short poem about the mon | identical | - | - | - | 1.47 | True |
| List three tips for a coding int | identical | - | - | - | 1.56 | True |

Gap = how much higher the plain path's choice scored than the graph path's choice, in logits. Median gap = the usual distance between the model's first and second choice over all positions. Half precision keeps about 3 significant digits, so scores near 20 are rounded in steps of about 0.016.
