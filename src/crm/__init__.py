from crm.seed import build_seed, open_readonly

CUSTOMERS = {
    "CUST-001": {"name": "Amara Diallo", "plan": "enterprise", "seats": 120},
    "CUST-002": {"name": "Jonas Weber", "plan": "pro", "seats": 15},
    "CUST-003": {"name": "Priya Raman", "plan": "starter", "seats": 3},
}


def get_customer(customer_id: str) -> dict:
    if customer_id not in CUSTOMERS:
        return {"error": "customer not found", "customer_id": customer_id}
    return CUSTOMERS[customer_id]


GET_CUSTOMER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_customer",
        "description": "Look up a customer by id.",
        "parameters": {
            "type": "object",
            "properties": {"customer_id": {"type": "string"}},
            "required": ["customer_id"],
        },
    },
}
