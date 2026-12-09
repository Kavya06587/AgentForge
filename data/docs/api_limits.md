---
title: Acme Cloud API Rate Limits
access: public
---
# Rate Limits
The free tier allows 60 requests per minute. The Pro tier allows 600 requests per minute. The Enterprise tier allows 6000 requests per minute with burst capacity.

# Error Handling
When the limit is exceeded the API returns HTTP 429 with a Retry-After header. Clients should use exponential backoff starting at 1 second.

# Authentication
All requests need a bearer token in the Authorization header. Tokens expire after 90 days and can be rotated from the developer console.
