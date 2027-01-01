//! Threads kept ready for work that is over in a fraction of a millisecond.
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

type Work = &'static (dyn Fn(usize) + Sync);

#[derive(Clone)]
struct Job {
    next: Arc<AtomicUsize>,
    done: Arc<AtomicUsize>,
    broke: Arc<AtomicBool>,
    count: usize,
    work: Work,
}

#[derive(Default)]
struct Queue {
    number: u64,
    job: Option<Job>,
}

pub struct Pool {
    queue: Arc<(Mutex<Queue>, Condvar)>,
    threads: usize,
    one: Mutex<()>, // one job at a time
}

pub fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool::new(std::thread::available_parallelism().map_or(4, |n| n.get().saturating_sub(2).clamp(1, 24))))
}

impl Pool {
    fn new(threads: usize) -> Pool {
        let queue: Arc<(Mutex<Queue>, Condvar)> = Arc::default();
        for _ in 1..threads {
            let queue = queue.clone();
            std::thread::spawn(move || {
                let mut seen = 0;
                loop {
                    let job = {
                        let mut q = queue.0.lock().unwrap();
                        while q.number == seen || q.job.is_none() {
                            seen = q.number;
                            q = queue.1.wait(q).unwrap();
                        }
                        seen = q.number;
                        q.job.clone().unwrap()
                    };
                    job.run();
                }
            });
        }
        Pool { queue, threads, one: Mutex::new(()) }
    }

    /// Calls work(0) .. work(count - 1), spread over the threads, and returns when all are done. Panics if one did.
    pub fn each(&self, count: usize, work: &(dyn Fn(usize) + Sync)) {
        if count < 2 || self.threads < 2 {
            (0..count).for_each(work);
            return;
        }
        let _one = self.one.lock().unwrap_or_else(|e| e.into_inner());
        // Safety: `work` is only called for an index below `count`, each once, and this function doesn't return before
        // `done` says all of those calls are over; a thread that comes late takes an index past the end and leaves.
        let work: Work = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Work>(work) };
        let job = Job { next: Arc::default(), done: Arc::default(), broke: Arc::default(), count, work };
        {
            let mut q = self.queue.0.lock().unwrap();
            q.number += 1;
            q.job = Some(job.clone());
        }
        self.queue.1.notify_all();
        job.run();
        let mut turns = 0u32;
        while job.done.load(Acquire) < count {
            turns += 1;
            if turns < 20_000 { std::hint::spin_loop() } else { std::thread::yield_now() }
        }
        self.queue.0.lock().unwrap().job = None;
        assert!(!job.broke.load(Acquire), "a part of the work panicked");
    }
}

impl Job {
    fn run(&self) {
        loop {
            let i = self.next.fetch_add(1, AcqRel);
            if i >= self.count {
                return;
            }
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (self.work)(i))).is_err() {
                self.broke.store(true, Release);
            }
            self.done.fetch_add(1, AcqRel);
        }
    }
}

/// A slice whose elements are written by several threads, each its own.
pub struct Parts<'a, X>(*mut X, usize, std::marker::PhantomData<&'a mut [X]>);
unsafe impl<X: Send> Sync for Parts<'_, X> {}

impl<'a, X> Parts<'a, X> {
    pub fn new(x: &'a mut [X]) -> Self {
        Parts(x.as_mut_ptr(), x.len(), std::marker::PhantomData)
    }

    /// # Safety
    /// No two threads may hold overlapping ranges.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn get(&self, from: usize, len: usize) -> &mut [X] {
        assert!(from.checked_add(len).is_some_and(|end| end <= self.1));
        std::slice::from_raw_parts_mut(self.0.add(from), len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_index_once() {
        let p = Pool::new(6);
        for count in [0, 1, 2, 5, 1000] {
            let seen: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();
            for _ in 0..200 {
                p.each(count, &|i| {
                    seen[i].fetch_add(1, Relaxed);
                });
            }
            assert!(seen.iter().all(|s| s.load(Relaxed) == 200));
        }
    }

    #[test]
    fn a_panic_comes_out_and_the_pool_goes_on() {
        let p = Pool::new(4);
        let broke = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.each(50, &|i| assert!(i != 17))));
        assert!(broke.is_err());
        let n = AtomicUsize::new(0);
        p.each(50, &|_| {
            n.fetch_add(1, Relaxed);
        });
        assert_eq!(n.load(Relaxed), 50);
    }
}
