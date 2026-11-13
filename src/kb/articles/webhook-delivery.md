Webhooks deliver events to a registered HTTPS endpoint within 30
seconds of the event. Deliveries are signed with the endpoint's secret
in the X-Signature header; verify it before trusting the payload.

A delivery that fails, times out after 10 seconds, or returns a
non-2xx status is retried up to 5 times over 24 hours with exponential
backoff. After the fifth failed attempt the endpoint is disabled and
the owner is notified by email.

Disabled endpoints can be re-enabled from Developer settings, which
also re-sends the events missed while disabled.
