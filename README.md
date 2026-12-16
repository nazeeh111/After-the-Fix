# After the Fix

When a reasoning system trains on its own accepted answers, what survives a verifier repair? This experiment separates old training examples from changes to the learner, its optimizer and the answers it can still produce.

## Try a verifier switch

Use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m aft.demo --task add --delay 4 --recovery 6
python -m aft.demo --task route
```

The demonstration warms up a small neural sequence model on generated traces. It resets the optimizer and trains on the model's own accepted traces. A clean and faulty run start with the same model, optimizer, archive, prompts and sampling draws. At discovery, the patch changes only the checker for new proposals. Look for zero new bad admissions while bad examples can still be replayed. A third run keeps the fault.

These development runs are examples of the procedure. They establish no comparative outcome. The models solve bounded sequential tasks with a supplied local context. They do not use a pretrained chat model or an external corpus.

[Task generator and independent scorer](aft/tasks.py) · [Neural policies](aft/model.py) · [Training loop](aft/loop.py) · [Tests](tests/test_loop.py)

The design combines [ReST-EM](https://arxiv.org/abs/2312.06585) with the [verifier-switch experiment in population serving](https://akshat57.github.io/blog/population-serving/). It adds a persistent replay archive to iterative filtered self-training and uses gradient updates.

Original code, model weights and generated data are released under the [MIT license](LICENSE).
