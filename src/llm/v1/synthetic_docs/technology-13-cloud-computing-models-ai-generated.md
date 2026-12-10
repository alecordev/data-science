# Cloud Computing Models

Cloud computing means renting computing resources, such as servers, storage and databases, over the internet from a provider instead of buying and running your own hardware. The best-known providers are Amazon Web Services, Microsoft Azure and Google Cloud. The main appeal is flexibility: you pay for what you use and can scale up or down within minutes.

## Why organisations use it

- **Lower upfront cost.** There is no need to buy servers before knowing how much capacity is required.
- **Elasticity.** Resources can grow during busy periods and shrink afterwards.
- **Global reach.** Applications can be deployed close to users in many regions.
- **Managed services.** Providers operate databases, queues and machine-learning tools, reducing the operating burden.

## Service models

Cloud services are often described in layers, according to how much the customer manages.

**Infrastructure as a Service (IaaS).** The provider supplies virtual machines, storage and networks. The customer installs and manages the operating system and applications. Example: renting a virtual server.

**Platform as a Service (PaaS).** The provider also manages the operating system and runtime. The customer deploys code or containers. Example: a managed application hosting service.

**Software as a Service (SaaS).** The provider supplies a complete application accessed through a browser. Examples include email, spreadsheets and customer-management tools.

**Serverless or Functions as a Service.** The customer uploads small functions that run in response to events, and the provider handles all servers. Billing is by execution time. There are still servers, but the customer does not manage them.

## Deployment models

- **Public cloud.** Resources are shared among many customers on a provider's infrastructure.
- **Private cloud.** Infrastructure is dedicated to a single organisation, on its premises or hosted.
- **Hybrid cloud.** A mixture of private and public, connected so that workloads can move between them.
- **Multi-cloud.** Using services from more than one provider, to avoid dependence or to use the best tool for each job.

## Key technologies

**Virtualisation** lets one physical machine run many isolated virtual machines. **Containers**, popularised by Docker, package an application and its dependencies and share the host's kernel, so they start quickly and use fewer resources. **Kubernetes** is a system for deploying and scaling containers across clusters.

## Shared responsibility

Security in the cloud is a shared responsibility. The provider secures the physical data centres and the underlying platform. The customer is responsible for configuring access, protecting data and keeping its applications up to date. Many publicised data leaks have resulted from storage that customers mistakenly left open to the public.

## Trade-offs

Cloud costs can rise unexpectedly if usage is not monitored, and moving away from a provider can be difficult, a problem called vendor lock-in. Latency, regulation about where data may be stored, and outages at large providers are also considerations. Good practice includes tagging resources, setting budgets and alerts, and designing applications to tolerate failures.
