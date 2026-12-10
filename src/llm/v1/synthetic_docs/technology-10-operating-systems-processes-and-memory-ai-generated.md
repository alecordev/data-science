# Operating Systems: Processes and Memory

An operating system, or OS, is the software that manages a computer's hardware and provides services to programs. Windows, macOS, Linux, Android and iOS are all operating systems. Without one, every program would have to deal directly with disks, screens and network cards, and programs could interfere with each other.

## The kernel

The core of the operating system is the **kernel**. It runs with special privileges and controls access to the processor, memory and devices. Ordinary programs run in **user mode**, with restricted rights. When a program needs a service, such as reading a file, it makes a **system call**, which transfers control to the kernel. This separation protects the system from faulty or malicious programs.

## Processes and threads

A **process** is a running program, together with its memory, open files and other resources. A computer may have hundreds of processes at once. A **thread** is a unit of execution inside a process, and threads in the same process share memory. Using several threads lets a program do more than one task at a time.

Typical process states are running, ready to run and waiting, for example for data from a disk. The OS keeps track of each process in a data structure called a process control block.

## Scheduling

There are usually more processes than CPU cores, so the **scheduler** decides which runs next. It gives each a short slice of time, often a few milliseconds, and switches between them rapidly, so that they appear to run simultaneously. Saving one process's state and loading another's is called a **context switch**, and it has a cost. Schedulers balance fairness, responsiveness and throughput, and may favour interactive programs over background jobs.

## Virtual memory

Every process is given the illusion that it has its own large, private block of memory, called a **virtual address space**. The hardware, through a memory management unit, and the kernel translate virtual addresses to physical addresses in RAM using **page tables**. Memory is divided into fixed-size blocks called **pages**, commonly 4 kilobytes.

Virtual memory brings several benefits:

- **Isolation.** One process cannot read or overwrite another's memory.
- **Flexibility.** Pages of a process need not be contiguous in physical memory.
- **Sharing.** Libraries can be loaded once and mapped into many processes.
- **Overcommitment.** Pages not currently needed can be moved to disk.

When a program touches a page not in RAM, a **page fault** occurs, and the kernel loads it from disk. If the system is short of memory and constantly swapping pages in and out, performance collapses, a state called thrashing.

## Files and devices

The OS also provides a **file system**, which organises data on storage into files and directories, and **drivers**, which let it communicate with devices. On Unix-like systems, many resources are presented as files, which gives a simple, uniform interface.

## Why it matters

Understanding processes and memory helps explain common experiences, such as a program crashing without taking down the computer, why a machine slows down when memory is full, and why closing a program frees up resources.
