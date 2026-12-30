# Interrupted GRPO fit

I stopped this fit on the Mac during the update for group 60 after more than three minutes on that step. The system had reported elevated memory pressure. The process took about 21 minutes from model load to interruption. It did not save an adapter.

- The code was [9c494e6](https://github.com/slavadubrov/post-training-lab/tree/9c494e603284f3b30c68d88dad51f9caa10cf135). It ran the first GRPO command in `run_grpo.sh validation` with learning rate 1e-5, seed 42, rank 8 and four attempts per question.
- [The log](groups.txt) ends after 59 completed groups, 16 with an optimizer step. [The traces](traces.jsonl) also contain the four attempts for group 60 because the trainer saves the samples before the update. They contain 16,634 generated tokens and 699 seconds of sampling across all 240 attempts.
- The replacement runs release unused Metal buffers between groups and combine identical terms before computing their gradients. Floating point summation can differ. The runs produced different samples despite the same seed. Only the complete runs with the updated implementation entered model selection.
