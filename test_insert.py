"""Insert one sample request log row for local testing."""

from db_manager import db


def main():
    db.ensure_request_logs_table()
    ok = db.log_request(
        user_id=0,
        chat_id=0,
        username="local_test",
        request_type="query",
        user_message="test insert",
        llm_response="test response",
        response_time_ms=1,
        status="success",
    )
    if ok:
        print("Sample insert succeeded.")
    else:
        print("Sample insert failed.")


if __name__ == "__main__":
    main()