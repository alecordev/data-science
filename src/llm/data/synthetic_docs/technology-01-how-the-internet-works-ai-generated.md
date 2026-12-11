# How the Internet Works

The internet is a global network of networks. No single organisation owns it. Instead, thousands of internet service providers, universities, companies and governments operate their own networks and agree to exchange data with each other using shared rules, called protocols. Understanding a few core ideas explains how a message sent from your laptop reaches a server on another continent.

## Packets

Data on the internet is split into small pieces called packets. Each packet carries a chunk of the content plus a header with the sender's and receiver's addresses. Packets from one message may take different routes and arrive out of order. The receiving computer reassembles them. This design, called packet switching, makes better use of shared links than reserving a dedicated circuit for each conversation, as the old telephone system did.

## Addresses and routing

Every device on the internet has an **IP address**, such as 203.0.113.7 in the older IPv4 format, or a longer IPv6 address such as 2001:db8::1. IPv6 was created because IPv4 offers only about 4.3 billion addresses, which is not enough for every device.

A **router** is a device that reads the destination address on each packet and forwards it toward its target. Routers rely on tables built with routing protocols. Between large networks, a protocol called BGP, the Border Gateway Protocol, lets networks announce which addresses they can reach.

## Layers of protocols

The internet works through layers, each handling a different job:

1. **Link layer.** Moves bits across one physical connection, such as Wi-Fi or Ethernet.
2. **Internet layer.** IP delivers packets between networks.
3. **Transport layer.** TCP provides reliable delivery, resending lost packets and controlling speed. UDP is faster and simpler, but does not guarantee delivery, and is used for streaming and some games.
4. **Application layer.** Protocols such as HTTP for web pages and SMTP for email define what the data means.

## Names: the Domain Name System

People prefer names to numbers. The **Domain Name System**, or DNS, translates names like `example.org` into IP addresses. When you type a name, your device asks a resolver, usually run by your internet provider or a public service. The resolver may consult root servers, then servers for the top-level domain such as `.org`, then the servers of the domain itself. Answers are cached to save time.

## A web request in brief

1. Your browser asks DNS for the server's address.
2. It opens a TCP connection and negotiates encryption using TLS.
3. It sends an HTTP request for a page.
4. The server replies with the content, split across many packets.
5. Your browser assembles the page, requesting images and scripts as needed.

## Physical infrastructure

Most intercontinental traffic travels through undersea fibre-optic cables, which carry light signals. Data centres, exchange points and cable landing stations are important nodes. Satellites provide coverage in remote areas.

The internet's resilience comes from redundancy: if a link fails, routers find another path. At the same time, it depends on trust between networks, and incidents such as misrouted traffic or outages show that its design has weaknesses that engineers continue to address.
