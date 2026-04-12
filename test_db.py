"""Quick PostgreSQL connectivity check."""

from db_manager import db


def main():
    conn = db.get_connection()
    if conn:
        print("PostgreSQL connection successful.")
        conn.close()
    else:
        print("PostgreSQL connection failed or missing env vars.")


if __name__ == "__main__":
    main()