# Relational Databases and SQL

A database is an organised collection of data that many programs and people can store, search and update. The most widely used kind is the **relational database**, based on a model proposed by Edgar F. Codd of IBM in 1970. Systems such as PostgreSQL, MySQL, SQLite, Oracle and Microsoft SQL Server all follow this model and use a language called SQL.

## Tables, rows and columns

Data is arranged in **tables**. Each table represents one kind of thing, such as customers or orders. A **row** is one record, such as a single customer, and a **column** is one attribute, such as name or email address. Each column has a type, for example integer, text, date or decimal number.

A **primary key** is a column, or set of columns, whose value identifies each row uniquely. A **foreign key** is a column that refers to the primary key of another table. For example, an `orders` table might have a `customer_id` column that points to the `customers` table. These links let the database represent relationships without repeating data.

## Normalisation

Good design avoids duplicating facts. If a customer's address is copied into every order, a change must be made in many places, and mistakes are likely. **Normalisation** is the practice of splitting data into separate tables so that each fact is stored once. Designers aim for forms of organisation such as third normal form, although they sometimes denormalise on purpose to make reading faster.

## SQL

SQL stands for Structured Query Language. It is declarative: you describe the result you want, and the database decides how to compute it. Basic commands include:

```sql
SELECT name, email FROM customers WHERE country = 'Spain' ORDER BY name;

INSERT INTO customers (name, email, country) VALUES ('Ana', 'ana@example.org', 'Spain');

UPDATE customers SET country = 'Portugal' WHERE id = 42;

DELETE FROM customers WHERE id = 42;
```

A **join** combines rows from different tables:

```sql
SELECT c.name, o.total
FROM customers AS c
JOIN orders AS o ON o.customer_id = c.id
WHERE o.total > 100;
```

Aggregation uses functions such as `COUNT`, `SUM` and `AVG` with `GROUP BY` to summarise data.

## Transactions and ACID

Many databases guarantee reliability through **transactions**, groups of operations that succeed or fail together. The ACID properties describe this:

- **Atomicity:** all steps happen or none do.
- **Consistency:** rules such as keys and constraints are never broken.
- **Isolation:** concurrent transactions do not see each other's half-finished work.
- **Durability:** once committed, changes survive a crash.

A classic example is transferring money: subtracting from one account and adding to another must both succeed.

## Indexes

An **index** is a data structure, often a B-tree, that lets the database find rows without scanning a whole table, much like the index of a book. Indexes speed up searches but take space and slow down writes, so they should be chosen with care. Tools such as `EXPLAIN` show how the database plans to run a query.

## Relational and other databases

Relational databases are strong for structured data and complex queries. So-called NoSQL systems, including document stores and key-value stores, may scale more easily across many servers or fit loosely structured data. Many projects use both, and modern relational systems have added features such as JSON columns and vector search.
