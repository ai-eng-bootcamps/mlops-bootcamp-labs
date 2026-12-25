# retrain_dag.py
# requires: apache-airflow (any 3.x; tested against 3.2.2) in a SEPARATE
# virtual environment - do not install Airflow into the lab's MLflow venv.
#
# Expresses the lab's train -> register -> ct_check flow as an Airflow DAG.
# Parsing this file does not require the MLflow server, the lab venv, or a
# running Airflow scheduler: all lab imports live inside the task bodies,
# which only execute when a task actually runs.

from datetime import datetime, timedelta

from airflow.sdk import dag, task

# In production, each task would submit work to infrastructure that runs it
# (a K8s Job, a SageMaker training job). Here the "infrastructure" is the lab
# scripts you already wrote, invoked with the lab venv's Python so the task
# process has mlflow + scikit-learn available.
LAB_PYTHON = ".venv/bin/python"  # relative to the lab directory


def run_lab_script(script: str) -> None:
    """Invoke one of the existing lab scripts as a subprocess.

    The orchestrator coordinates; the scripts do the work. check=True makes
    a nonzero exit fail the task, which is what triggers Airflow's retry
    machinery.
    """
    import subprocess

    subprocess.run([LAB_PYTHON, script], check=True)


@dag(
    dag_id="wine_classifier_ct",
    # The schedule replaces the lab's "run retrain_trigger.py by hand" step
    # and the capstone's cron entry: weekly, Sunday 02:00.
    schedule="0 2 * * 0",
    start_date=datetime(2026, 1, 1),
    # catchup=False: do not backfill a run for every missed week since
    # start_date. For CT you almost always want this - retraining on today's
    # data 20 times in a row proves nothing.
    catchup=False,
    # Per-step retries with exponential-ish spacing. This is the feature cron
    # cannot give you: a transient MLflow-server hiccup in ct_check does not
    # rerun training.
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    tags=["module-2", "ct"],
)
def wine_classifier_ct():
    # TODO 1: define three tasks with @task, each calling run_lab_script on one
    #         lab script: train (train.py), register (register_best_model.py)
    #         and ct_check (retrain_trigger.py)
    # TODO 2: give register retries=0: registering is not safe to run twice
    # TODO 3: chain the tasks so register waits for train, and ct_check waits
    #         for register
    raise NotImplementedError("Module 2: implement wine_classifier_ct - see the lab")


ct_dag = wine_classifier_ct()

if __name__ == "__main__":
    # Parse-time self-check: importing this file built the DAG object, so if
    # we got here, the DAG is structurally valid. Print the task graph.
    print(f"DAG {ct_dag.dag_id!r} parsed OK. Schedule: {ct_dag.schedule}")
    for t in sorted(ct_dag.tasks, key=lambda t: t.task_id):
        print(f"  {t.task_id}: retries={t.retries}, "
              f"downstream={sorted(t.downstream_task_ids)}")
