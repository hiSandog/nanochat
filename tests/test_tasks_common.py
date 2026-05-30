import pytest

from tasks.common import Task


class DummyTask(Task):
    def __init__(self, size=10, **kwargs):
        super().__init__(**kwargs)
        self.size = size

    @property
    def eval_type(self):
        return "generative"

    def num_examples(self):
        return self.size

    def get_example(self, index):
        return index

    def evaluate(self, problem, completion):
        return 0


def test_task_slice_getitem_respects_logical_bounds():
    task = DummyTask(start=2, stop=7, step=2)

    assert len(task) == 3
    assert [task[i] for i in range(len(task))] == [2, 4, 6]

    with pytest.raises(AssertionError, match="out of range"):
        task[len(task)]

    with pytest.raises(AssertionError, match="out of range"):
        task[-1]
