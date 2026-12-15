# Day 09 — Multi-Tenant RAG Security: Pre-Filtering vs Post-Filtering Bugs

Fetching top-K vectors globally across all tenants and checking `if tenant_id == user_id` in Python breaks production RAG in two ways: either another tenant fills top-K and you return **0 results**, or one missed filter check causes a **direct cross-tenant data leak**.

## Key Engineering Takeaways

1. **Strict Vector DB Pre-Filtering**
   - Always apply `tenant_id` and RBAC metadata predicates **inside the vector DB before similarity scoring** so only allowed documents enter the candidate pool.
2. **Partitioned Namespaces / Separate Collections**
   - Isolate sensitive enterprise tenants physically or logically into dedicated collections/namespaces (`ns_cust_a`, `ns_cust_b`) so cross-tenant scans cannot happen.
3. **Server-Side JWT Claim Enforcement**
   - Extract `tenant_id` and `role` strictly from a server-verified JWT token—never trust `tenant_id` passed in the client request payload.

## Run the Demo

```bash
python day-09-metadata-filtering-security/tenant_filter_demo.py
```

## Next Episode

- **Day 10:** Query Transformation: HyDE, Multi-Query Expansion & Decomposition
