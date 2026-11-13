The REST API allows 120 requests per minute per API key. When the limit
is hit the API returns HTTP 429 with a Retry-After header giving the
seconds until the key is unblocked.

Clients should retry 429 responses with exponential backoff and honour
Retry-After. Requests rejected for rate limiting do not count against
billing usage.

Bulk endpoints count as 10 requests each. Higher limits are available
on the enterprise plan by contacting support.
