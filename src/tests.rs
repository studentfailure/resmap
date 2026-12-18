use std::{sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}}, time::Duration};

use crate::{Builder, Fetch};

#[derive(Clone, Default)]
struct CountingFetch
{
  calls: Arc<AtomicUsize>
}

impl CountingFetch
{
  fn calls(&self) -> usize
  {
    self.calls.load(Ordering::SeqCst)
  }
}

impl Fetch for CountingFetch
{
  type Key = u32;
  type Value = String;

  async fn fetch(&self, k: &u32) -> Option<String>
  {
    self.calls.fetch_add(1, Ordering::SeqCst);
    (*k != 0).then(|| format!("value-{k}"))
  }
}

const LONG: Duration = Duration::from_secs(60);

#[tokio::test]
async fn miss_fetches_value()
{
  let fetch = CountingFetch::default();
  let map = Builder::new(fetch.clone(), LONG).build();

  assert_eq!(map.get(&1).await.as_deref().map(String::as_str), Some("value-1"));
  assert_eq!(fetch.calls(), 1);
}

#[tokio::test]
async fn hit_does_not_refetch()
{
  let fetch = CountingFetch::default();
  let map = Builder::new(fetch.clone(), LONG).build();

  let first = map.get(&1).await.unwrap();
  let second = map.get(&1).await.unwrap();

  assert_eq!(fetch.calls(), 1);
  assert!(Arc::ptr_eq(&first, &second), "hit should hand out the cached Arc");
}

#[tokio::test]
async fn failed_fetch_is_not_cached()
{
  let fetch = CountingFetch::default();
  let map = Builder::new(fetch.clone(), LONG).build();

  assert!(map.get(&0).await.is_none());
  assert!(map.keys().await.is_empty());

  assert!(map.get(&0).await.is_none());
  assert_eq!(fetch.calls(), 2, "a None result should be fetched again next time");
}

#[tokio::test]
async fn keys_and_values_list_cached_entries()
{
  let fetch = CountingFetch::default();
  let map = Builder::new(fetch.clone(), LONG).capacity(8).build();

  for k in 1..=3
  {
    map.get(&k).await;
  }

  let mut keys = map.keys().await;
  keys.sort();
  assert_eq!(keys, vec![1, 2, 3]);

  let mut values: Vec<String> = map.values().await.iter().map(|v| String::clone(v)).collect();
  values.sort();
  assert_eq!(values, vec!["value-1", "value-2", "value-3"]);
  assert_eq!(fetch.calls(), 3);
}

#[tokio::test]
async fn clones_share_the_cache()
{
  let fetch = CountingFetch::default();
  let map = Builder::new(fetch.clone(), LONG).build();
  let other = map.clone();

  map.get(&1).await;
  other.get(&1).await;

  assert_eq!(fetch.calls(), 1);
}

#[tokio::test]
async fn custom_hasher_works()
{
  type Hasher = std::hash::BuildHasherDefault<std::hash::DefaultHasher>;

  let fetch = CountingFetch::default();
  let map = Builder::new_with_hasher(fetch.clone(), LONG, Hasher::default()).build();

  assert_eq!(map.get(&7).await.as_deref().map(String::as_str), Some("value-7"));
  map.get(&7).await;
  assert_eq!(fetch.calls(), 1);
}

// The timing tests run on tokio's paused clock: sleeps jump straight to the next
// timer, so they finish instantly and land on exact times every run.

#[tokio::test(start_paused = true)]
async fn idle_entries_are_swept()
{
  let lifetime = Duration::from_millis(100);
  let fetch = CountingFetch::default();
  let map = Builder::new(fetch.clone(), lifetime).build();

  map.get(&1).await;
  assert_eq!(map.keys().await, vec![1]);

  // Idle past the lifetime, plus at least one full sweep interval (1.75x).
  tokio::time::sleep(lifetime * 5).await;
  assert!(map.keys().await.is_empty(), "idle entry should have been swept");

  map.get(&1).await;
  assert_eq!(fetch.calls(), 2, "swept entry should be fetched again");
}

#[tokio::test(start_paused = true)]
async fn reads_keep_entries_alive()
{
  let lifetime = Duration::from_millis(100);
  let fetch = CountingFetch::default();
  let map = Builder::new(fetch.clone(), lifetime).build();

  map.get(&1).await;

  // Read well inside the lifetime, across several sweep intervals.
  for _ in 0..25
  {
    tokio::time::sleep(lifetime / 5).await;
    map.get(&1).await;
  }

  assert_eq!(fetch.calls(), 1, "an entry read regularly should never be swept");
}

#[tokio::test(start_paused = true)]
async fn sweeper_stops_after_map_is_dropped()
{
  let lifetime = Duration::from_millis(50);
  let handle = Arc::new(Mutex::new(None));
  let slot = Arc::clone(&handle);

  let map = Builder::new(CountingFetch::default(), lifetime)
    .spawning(move |fut| {
      let join = tokio::spawn(fut);
      let abort = join.abort_handle();
      *slot.lock().unwrap() = Some(abort);
      join
    })
    .build();

  let abort = handle.lock().unwrap().take().expect("custom spawner should have been called");
  assert!(!abort.is_finished());

  drop(map);

  // The sweeper checks its refcount once per sweep interval (1.75x lifetime).
  tokio::time::sleep(lifetime * 6).await;
  assert!(abort.is_finished(), "sweeper should exit once the map is gone");
}

/// Takes `delay` to fetch, then returns `"value-{key}"`, or `None` when `fail` is set.
#[derive(Clone)]
struct SlowFetch
{
  delay: Duration,
  fail: bool,
  calls: Arc<AtomicUsize>
}

impl SlowFetch
{
  fn new(delay: Duration, fail: bool) -> Self
  {
    Self { delay, fail, calls: Arc::default() }
  }

  fn calls(&self) -> usize
  {
    self.calls.load(Ordering::SeqCst)
  }
}

impl Fetch for SlowFetch
{
  type Key = u32;
  type Value = String;

  async fn fetch(&self, k: &u32) -> Option<String>
  {
    self.calls.fetch_add(1, Ordering::SeqCst);
    tokio::time::sleep(self.delay).await;
    (!self.fail).then(|| format!("value-{k}"))
  }
}

#[tokio::test(start_paused = true)]
async fn concurrent_misses_share_one_fetch()
{
  let fetch = SlowFetch::new(Duration::from_millis(50), false);
  let map = Builder::new(fetch.clone(), LONG).build();

  let (a, b, c, d) = tokio::join!(map.get(&1), map.get(&1), map.get(&1), map.get(&1));
  let (a, b, c, d) = (a.unwrap(), b.unwrap(), c.unwrap(), d.unwrap());

  assert_eq!(fetch.calls(), 1, "concurrent misses on one key should fetch once");
  assert!(Arc::ptr_eq(&a, &b) && Arc::ptr_eq(&a, &c) && Arc::ptr_eq(&a, &d), "every caller should get the same Arc");
}

#[tokio::test(start_paused = true)]
async fn spawned_tasks_share_one_fetch()
{
  let fetch = SlowFetch::new(Duration::from_millis(50), false);
  let map = Builder::new(fetch.clone(), LONG).build();

  // Also proves `get`'s future is Send, so callers can spawn it.
  let tasks: Vec<_> = (0..8)
    .map(|_| {
      let map = map.clone();
      tokio::spawn(async move { map.get(&1).await })
    })
    .collect();

  for task in tasks
  {
    assert_eq!(task.await.unwrap().as_deref().map(String::as_str), Some("value-1"));
  }
  assert_eq!(fetch.calls(), 1);
}

#[tokio::test(start_paused = true)]
async fn concurrent_misses_on_different_keys_fetch_in_parallel()
{
  let delay = Duration::from_millis(50);
  let fetch = SlowFetch::new(delay, false);
  let map = Builder::new(fetch.clone(), LONG).build();

  let started = tokio::time::Instant::now();
  let (a, b) = tokio::join!(map.get(&1), map.get(&2));

  assert_eq!((a.unwrap().as_str(), b.unwrap().as_str()), ("value-1", "value-2"));
  assert_eq!(fetch.calls(), 2);
  assert_eq!(started.elapsed(), delay, "one key's fetch shouldn't block another's");
}

#[tokio::test(start_paused = true)]
async fn failed_concurrent_fetch_retries_for_each_waiter_and_cleans_up()
{
  let fetch = SlowFetch::new(Duration::from_millis(50), true);
  let map = Builder::new(fetch.clone(), LONG).build();

  let (a, b, c) = tokio::join!(map.get(&1), map.get(&1), map.get(&1));

  assert!(a.is_none() && b.is_none() && c.is_none());
  assert_eq!(fetch.calls(), 3, "each waiter should get its own attempt after a failure");
  assert_eq!(map.inner.read().await.len(), 0, "the empty slot should be removed by the last waiter");
}

#[tokio::test(start_paused = true)]
async fn cancelled_fetch_leaves_no_stuck_slot()
{
  let lifetime = Duration::from_millis(100);
  let fetch = SlowFetch::new(Duration::from_millis(50), false);
  let map = Builder::new(fetch.clone(), lifetime).build();

  // Drop the only caller mid-fetch.
  let timed_out = tokio::time::timeout(Duration::from_millis(10), map.get(&1)).await;
  assert!(timed_out.is_err());
  assert!(map.keys().await.is_empty(), "an unfinished fetch shouldn't show up as a key");

  // A later caller isn't stuck behind the cancelled fetch.
  assert_eq!(map.get(&1).await.as_deref().map(String::as_str), Some("value-1"));
  assert_eq!(fetch.calls(), 2);
}

#[tokio::test(start_paused = true)]
async fn fetch_longer_than_lifetime_is_not_swept_mid_fetch()
{
  let lifetime = Duration::from_millis(100);
  let fetch = SlowFetch::new(lifetime * 4, false);
  let map = Builder::new(fetch.clone(), lifetime).build();

  // Several sweeps run while this fetch is in flight.
  assert_eq!(map.get(&1).await.as_deref().map(String::as_str), Some("value-1"));
  assert_eq!(map.keys().await, vec![1]);
  assert_eq!(fetch.calls(), 1);
}

mod sync
{
  use super::*;
  use crate::sync::{Builder, Fetch};

  #[derive(Clone, Default)]
  struct SyncCountingFetch
  {
    calls: Arc<AtomicUsize>
  }

  impl Fetch for SyncCountingFetch
  {
    type Key = u32;
    type Value = String;

    fn fetch(&self, k: &u32) -> Option<String>
    {
      self.calls.fetch_add(1, Ordering::SeqCst);
      (*k != 0).then(|| format!("value-{k}"))
    }
  }

  #[test]
  fn hit_does_not_refetch()
  {
    let fetch = SyncCountingFetch::default();
    let map = Builder::new(fetch.clone(), LONG).build();

    assert_eq!(map.get(&1).as_deref().map(String::as_str), Some("value-1"));
    map.get(&1);
    assert_eq!(fetch.calls.load(Ordering::SeqCst), 1);
  }

  #[test]
  fn failed_fetch_is_not_cached()
  {
    let fetch = SyncCountingFetch::default();
    let map = Builder::new(fetch.clone(), LONG).build();

    assert!(map.get(&0).is_none());
    assert!(map.keys().is_empty());
  }

  /// Blocks the thread for `delay`, then returns `"value-{key}"`, or `None` when `fail` is set.
  /// Panics on the first call when `panic_once` is set.
  #[derive(Clone)]
  struct SyncSlowFetch
  {
    delay: Duration,
    fail: bool,
    panic_once: Arc<std::sync::atomic::AtomicBool>,
    calls: Arc<AtomicUsize>
  }

  impl SyncSlowFetch
  {
    fn new(delay: Duration, fail: bool) -> Self
    {
      Self { delay, fail, panic_once: Arc::default(), calls: Arc::default() }
    }

    fn calls(&self) -> usize
    {
      self.calls.load(Ordering::SeqCst)
    }
  }

  impl Fetch for SyncSlowFetch
  {
    type Key = u32;
    type Value = String;

    fn fetch(&self, k: &u32) -> Option<String>
    {
      self.calls.fetch_add(1, Ordering::SeqCst);
      if self.panic_once.swap(false, Ordering::SeqCst)
      {
        panic!("fetch failed hard");
      }
      std::thread::sleep(self.delay);
      (!self.fail).then(|| format!("value-{k}"))
    }
  }

  /// Runs `get(key)` on `threads` threads that all start at the same moment.
  fn get_on_threads(map: &crate::sync::ResMap<SyncSlowFetch>, key: u32, threads: usize) -> Vec<Option<Arc<String>>>
  {
    let barrier = Arc::new(std::sync::Barrier::new(threads));
    let handles: Vec<_> = (0..threads)
      .map(|_| {
        let map = map.clone();
        let barrier = Arc::clone(&barrier);
        std::thread::spawn(move || {
          barrier.wait();
          map.get(&key)
        })
      })
      .collect();
    handles.into_iter().map(|h| h.join().unwrap()).collect()
  }

  #[test]
  fn threads_share_one_fetch()
  {
    let fetch = SyncSlowFetch::new(Duration::from_millis(50), false);
    let map = Builder::new(fetch.clone(), LONG).build();

    let results: Vec<_> = get_on_threads(&map, 1, 8).into_iter().map(Option::unwrap).collect();

    assert_eq!(fetch.calls(), 1, "concurrent misses on one key should fetch once");
    assert!(results.iter().all(|r| Arc::ptr_eq(r, &results[0])), "every thread should get the same Arc");
  }

  #[test]
  fn failed_fetch_is_retried_by_each_waiting_thread()
  {
    let fetch = SyncSlowFetch::new(Duration::from_millis(20), true);
    let map = Builder::new(fetch.clone(), LONG).build();

    let results = get_on_threads(&map, 1, 3);

    assert!(results.iter().all(Option::is_none));
    assert_eq!(fetch.calls(), 3, "a failure isn't cached, so each waiter fetches in turn");
    assert!(map.keys().is_empty());
  }

  #[test]
  fn panicking_fetch_does_not_poison_the_shard()
  {
    let fetch = SyncSlowFetch::new(Duration::ZERO, false);
    fetch.panic_once.store(true, Ordering::SeqCst);
    let map = Builder::new(fetch.clone(), LONG).build();

    let worker = map.clone();
    let panicked = std::thread::spawn(move || worker.get(&1)).join();
    assert!(panicked.is_err(), "the first fetch should have panicked");

    // Same key, same shard: it must still be usable.
    assert_eq!(map.get(&1).as_deref().map(String::as_str), Some("value-1"));
    assert_eq!(fetch.calls(), 2);
  }

  #[test]
  fn idle_entries_are_swept()
  {
    let lifetime = Duration::from_millis(100);
    let fetch = SyncCountingFetch::default();
    let map = Builder::new(fetch.clone(), lifetime).build();

    map.get(&1);
    std::thread::sleep(lifetime * 5);

    assert!(map.keys().is_empty(), "idle entry should have been swept");
  }
}
