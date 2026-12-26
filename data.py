"""A made-up company handbook and a hand-labelled question set."""

DOCS = {
    "leave": "Employees receive 24 days of paid annual leave each year. Unused days, up to 8, carry over to the next year. Request time off in the HR portal two weeks ahead.",
    "sick": "If you are ill, tell your manager before 10 am. A doctor's note is needed for absences longer than three consecutive days. Sick leave is separate from annual leave.",
    "parental": "New parents of any gender get 26 weeks of fully paid parental leave after a birth or adoption. It can be split into two blocks within the first year.",
    "remote": "Staff may work from home up to three days a week. Tuesday and Thursday are office days for all teams. Fully remote arrangements need director approval.",
    "expenses": "Submit receipts within 30 days using form FIN-204. Claims above 500 dollars need approval from a department head. Reimbursement arrives with the next payroll.",
    "travel": "Book flights in economy class for trips under six hours. Hotels are capped at 180 dollars a night. Use the corporate travel tool for all bookings.",
    "laptop": "Every new hire is issued a laptop on the first day. Hardware is refreshed every three years. Report a lost or stolen device to IT security within one hour.",
    "password": "Passwords must be at least 14 characters and stored in the company password manager. Multi-factor authentication is mandatory on every account.",
    "vpn": "Connect to the VPN before opening internal systems from outside the office. Error VPN-809 usually means your home router blocks the tunnel; restart it or switch networks.",
    "printer": "Office printers release jobs when you tap your badge. Error PRN-112 means the toner is empty; raise a facilities ticket.",
    "payroll": "Salaries are paid on the last working day of each month. Payslips are available in the finance portal. Tax questions go to the payroll team.",
    "review": "Performance reviews happen twice a year, in April and October. Promotions are decided after the October cycle based on manager and peer feedback.",
    "learning": "Each person has an annual learning budget of 1200 dollars for courses, books and conferences. Ask your manager before booking anything above 400 dollars.",
    "health": "Health insurance starts on your first day and covers partners and children. Dental and vision are optional add-ons chosen during November enrolment.",
    "conduct": "Treat colleagues with respect. Harassment can be reported to HR or anonymously through the ethics hotline, and retaliation against reporters is forbidden.",
    "exit": "Resigning employees give one month of notice. Return all equipment on your final day. Unused leave is paid out with the last salary.",
}

# (question, relevant doc id, kind)
QUERIES = [
    ("How many vacation days do I get?", "leave", "paraphrase"),
    ("I feel unwell today, who should I inform?", "sick", "paraphrase"),
    ("time off after having a baby", "parental", "paraphrase"),
    ("Can I work from my house?", "remote", "paraphrase"),
    ("getting money back for something I bought for work", "expenses", "paraphrase"),
    ("maximum nightly price for accommodation", "travel", "paraphrase"),
    ("my computer was taken, what now?", "laptop", "paraphrase"),
    ("two factor login requirement", "password", "paraphrase"),
    ("when does my wage arrive?", "payroll", "paraphrase"),
    ("how do I get promoted?", "review", "paraphrase"),
    ("can the company pay for my training course?", "learning", "paraphrase"),
    ("is my spouse insured?", "health", "paraphrase"),
    ("someone is bullying me", "conduct", "paraphrase"),
    ("quitting the job: how much warning?", "exit", "paraphrase"),
    ("VPN-809", "vpn", "exact"),
    ("PRN-112", "printer", "exact"),
    ("FIN-204", "expenses", "exact"),
    ("carry over unused days", "leave", "exact"),
    ("economy class flights", "travel", "exact"),
    ("doctor's note", "sick", "exact"),
]
