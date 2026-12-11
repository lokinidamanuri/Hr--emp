from app.database import initialize_database, list_employees, DB_PATH

if __name__ == "__main__":
    initialize_database()
    print(f"SQLite database ready at {DB_PATH}")
    for e in list_employees():
        print(f"  {e['employee_id']} | {e['employee_name']} | {e['department']} | "
              f"annual {e['annual_leave_balance']} | sick {e['sick_leave_balance']}")
