Single sign-on (SSO) is configured under Security settings by an
administrator on the enterprise plan. The identity provider must
support SAML 2.0; Okta, Entra ID, and JumpCloud have step-by-step
guides.

The service provider metadata URL and the assertion consumer service
URL are shown during setup. Name ID must map to the user's email
address.

User provisioning over SCIM 2.0 can be enabled alongside SSO so that
deactivating a user in the identity provider removes their seat
automatically.
