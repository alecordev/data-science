# The HTTP Request Lifecycle

HTTP, the HyperText Transfer Protocol, is the language that web browsers and servers use to exchange information. Created by Tim Berners-Lee and colleagues at CERN around 1990 to 1991, it has evolved through several versions. When you open a web page, dozens of HTTP requests may take place within a second.

## Request and response

HTTP follows a simple pattern. A **client**, usually a browser, sends a **request**, and a **server** returns a **response**. A request has:

- a **method** that states the intended action,
- a **path** identifying the resource,
- **headers** carrying extra information, such as the language or type of content the client accepts,
- and sometimes a **body**, such as form data.

Common methods include:

| Method | Typical use |
|---|---|
| GET | Retrieve a resource |
| POST | Submit data or create something |
| PUT | Replace a resource |
| PATCH | Modify part of a resource |
| DELETE | Remove a resource |

A response has a **status code**, headers and usually a body. The status code is a three-digit number, grouped by its first digit:

- **2xx** success, such as 200 OK and 201 Created
- **3xx** redirection, such as 301 Moved Permanently
- **4xx** client error, such as 404 Not Found and 403 Forbidden
- **5xx** server error, such as 500 Internal Server Error and 503 Service Unavailable

## What happens when you visit a page

1. **Parse the URL.** A URL such as `https://example.org/articles?id=7` contains the scheme, the host, the path and a query string.
2. **Resolve the name.** The browser uses DNS to find the server's IP address.
3. **Connect.** It opens a TCP connection, and for HTTPS performs a TLS handshake to verify the server's certificate and agree on encryption keys.
4. **Send the request.** For example, `GET /articles?id=7`.
5. **Server processing.** The server may check cookies for a logged-in user, query a database, run application code and build a response. A load balancer may spread requests among many servers.
6. **Receive the response.** The HTML arrives, and the browser starts to parse it.
7. **Fetch more resources.** Stylesheets, scripts, images and fonts each need their own requests, although caching can avoid repeats.
8. **Render.** The browser builds a page layout and draws it, and scripts may then request more data in the background.

## State, cookies and caching

HTTP is **stateless**: each request is independent. To remember who you are, the server sets a **cookie**, a small piece of data that the browser sends back on later requests. Caching headers such as `Cache-Control` and `ETag` tell the browser and intermediate caches how long a copy is fresh and how to check whether it has changed.

## Versions

HTTP/1.1 opened one request at a time per connection, causing delays. HTTP/2 introduced multiplexing, letting many requests share a connection. HTTP/3 runs over a protocol called QUIC, which uses UDP and reduces delays caused by lost packets.

## Security

HTTPS wraps HTTP in TLS so that others cannot read or alter the traffic. Developers must also protect against threats such as cross-site scripting and request forgery, and must validate all input they receive.
