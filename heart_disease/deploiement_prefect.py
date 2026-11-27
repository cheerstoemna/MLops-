from prefect import serve
from prefect.schedules import Cron
from pipeline_prefect import all_flow, train_flow

if __name__ == "__main__":
    serve(
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedules=[
                Cron("*/15 * * * *", timezone="Africa/Tunis")            ],
        ),
        train_flow.to_deployment(
            name="ml-pipeline-train"
        ),
    )
