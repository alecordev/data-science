# Public-Key Cryptography

For most of history, secret messages relied on a shared secret. Both sender and receiver needed the same key, which created a problem: how can two people who have never met agree on a key without anyone else learning it? Public-key cryptography, also called asymmetric cryptography, solved this problem in the 1970s and now underpins secure communication on the internet.

## The basic idea

In a public-key system, each person has a pair of mathematically related keys:

- a **public key**, which can be shared with anyone, and
- a **private key**, which is kept secret.

What one key does, the other can undo. If someone encrypts a message with your public key, only your private key can decrypt it. Anyone can send you a secret, but only you can read it.

## Digital signatures

The same idea works in reverse to prove who wrote something. If you sign a message with your private key, anyone can use your public key to check that the signature is valid. This shows both that the message came from the key holder and that it has not been changed. In practice, the system signs a short fingerprint of the message, called a hash, rather than the whole message.

## Famous algorithms

- **Diffie–Hellman**, published in 1976 by Whitfield Diffie and Martin Hellman, lets two parties agree on a shared secret over an open channel.
- **RSA**, published in 1977 by Rivest, Shamir and Adleman, relies on the difficulty of factoring the product of two very large prime numbers. Multiplying them is easy, but recovering them from the product is very hard when the numbers are large.
- **Elliptic-curve cryptography** achieves similar security with much shorter keys, which makes it popular on phones and in modern protocols.

It was later revealed that British intelligence researchers at GCHQ, including James Ellis, Clifford Cocks and Malcolm Williamson, had found similar ideas earlier, but their work was classified.

## Hybrid encryption

Public-key operations are slow compared with symmetric ciphers such as AES. Real systems therefore combine the two. In a secure web connection using TLS, the browser and server use public-key methods to agree on a fresh session key, then use a fast symmetric cipher to protect the actual data.

## Trusting a public key

A remaining question is how to know that a public key really belongs to a specific person or website. Certificate authorities solve this by issuing digital certificates, which are signed statements binding a key to an identity. Your browser carries a list of trusted authorities, and it warns you if a site's certificate is invalid or expired.

## Future challenges

Large quantum computers, if built, could run an algorithm discovered by Peter Shor in 1994 that would break RSA and elliptic-curve systems. Researchers are therefore developing and standardising **post-quantum** algorithms, based on other mathematical problems, to prepare for that possibility.
