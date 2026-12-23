pub mod sync;

#[cfg(test)]
pub mod tests;

use std::{collections::HashMap, hash::{BuildHasher, RandomState}, sync::{Arc, atomic::AtomicU64}, time::Duration};
use std::hash as hash;

use tokio::{sync::{Mutex, RwLock}, task::JoinHandle, time::Instant};

const SWEEP_TIMESCALE: f32 = 1.75;
const FETCH_SHARDS: usize = 64;

pub trait Fetch
{
  type Key;
  type Value;
  type Error;
  fn fetch(&self, k: &Self::Key) -> impl std::future::Future<Output = Result<Option<Self::Value>, Self::Error>> + Send;
}

struct Sharded<const SIZE: usize>(Arc<[Mutex<()>; SIZE]>, RandomState);

impl<const SIZE: usize> Sharded<SIZE>
{
  fn new() -> Self
  {
    let locks = [(); SIZE].map(|_| Mutex::new(()));
    Self(Arc::new(locks), RandomState::new())
  }

  async fn lock<K, F, R>(&self, key: &K, f: F) -> R
    where
      K: hash::Hash,
      F: Future<Output = R>,
  {
    let index = (self.1.hash_one(key) as usize) % SIZE;
    let lock = &self.0[index];
    let _guard = lock.lock().await;
    let result = f.await;
    drop(_guard);
    result
  }
}

impl<const SIZE: usize> Clone for Sharded<SIZE>
{
  fn clone(&self) -> Self
  {
    Self(Arc::clone(&self.0), self.1.clone())
  }
}

pub(crate) struct Resource<T>
{
  value: Arc<T>,
  last_read: AtomicU64
}

impl<T> Resource<T>
{
  fn is_valid(&self, now: u64, max_age: Duration) -> bool
  {
    now.saturating_sub(self.last_read.load(std::sync::atomic::Ordering::Relaxed)) <= max_age.as_millis() as u64
  }
  
  fn get(&self, now: u64, renew: bool) -> Arc<T>
  {
    if renew
    {
      self.last_read.store(now, std::sync::atomic::Ordering::Relaxed); 
    }
    Arc::clone(&self.value)
  }
}

pub type SweepFuture = std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + Sync + 'static>>;

type AltSweeper = Box<dyn FnOnce(SweepFuture) -> JoinHandle<()> + Send + Sync + 'static>;

enum SweeperSpawn
{
  Default,
  Alternative(AltSweeper)
}

impl SweeperSpawn
{
  fn run<K, V, Hasher>(self, inner: InnerMap<K, V, Hasher>, lifetime: Duration) -> JoinHandle<()>
    where
      K: Eq + hash::Hash + Clone + Send + Sync + 'static,
      V: Send + Sync + 'static,
      Hasher: hash::BuildHasher + Send + Sync + 'static
  {
    match self
    {
      SweeperSpawn::Default => tokio::spawn(sweep(inner, lifetime)),
      SweeperSpawn::Alternative(spawn) => spawn(Box::pin(sweep(inner, lifetime)))
    }
  }
}

async fn sweep<K, V, Hasher>(inner: InnerMap<K, V, Hasher>, lifetime: Duration)
  where
    K: Send + Sync + Eq + hash::Hash + Clone + 'static,
    V: Send + Sync + 'static,
    Hasher: hash::BuildHasher + Send + Sync + 'static,
{
  loop
  {
    if Arc::strong_count(&inner.map) == 1
    {
      break;
    }
    
    let scaled_lifetime = (lifetime.as_millis() as f32 * SWEEP_TIMESCALE) as u64;
    tokio::time::sleep(Duration::from_millis(scaled_lifetime)).await;
    let mut invalid = Vec::new();

    {
      let map_read = inner.read().await;
      let now = inner.now();
      for (key, resource) in map_read.iter()
      {
        let last_read = resource.last_read.load(std::sync::atomic::Ordering::Relaxed);
        if now.saturating_sub(last_read) > lifetime.as_millis() as u64
        {
          invalid.push(K::clone(key));
        }
      }
    }

    let mut map_write = inner.write().await;
    invalid.into_iter().for_each(|key| { map_write.remove(&key); });
  }
}

pub(crate) struct InnerMap<K, V, Hasher>
{
  map: Arc<RwLock<HashMap<K, Resource<V>, Hasher>>>,
  anchor: Instant
}

impl<K, V, Hasher> Clone for InnerMap<K, V, Hasher>
{
  fn clone(&self) -> Self
  {
    Self
    {
      map: Arc::clone(&self.map),
      anchor: self.anchor
    }
  }
}

impl<K, V, Hasher> InnerMap<K, V, Hasher>
  where
    K: Eq + hash::Hash + Clone,
    Hasher: hash::BuildHasher,
{
  fn new(capacity: usize, hasher: Hasher) -> Self
  {
    Self
    {
      map: Arc::new(RwLock::new(HashMap::with_capacity_and_hasher(capacity, hasher))),
      anchor: Instant::now()
    }
  }

  fn now(&self) -> u64
  {
    self.anchor
      .elapsed()
      .as_millis() as u64
  }

  async fn read(&self) -> tokio::sync::RwLockReadGuard<'_, HashMap<K, Resource<V>, Hasher>>
  {
    self.map.read().await
  }

  async fn write(&self) -> tokio::sync::RwLockWriteGuard<'_, HashMap<K, Resource<V>, Hasher>>
  {
    self.map.write().await
  }
}

pub struct ResMap<F, Hasher = RandomState>
  where
    F: Fetch,
    Hasher: hash::BuildHasher,
{
  fetch: F,
  inner: InnerMap<F::Key, F::Value, Hasher>,
  sharded_fetch_locks: Sharded<FETCH_SHARDS>,
  lifetime: Duration,
  renew_on_access: bool
}

impl<F> Clone for ResMap<F, RandomState>
  where
    F: Fetch + Clone
{
  fn clone(&self) -> Self
  {
    Self
    {
      fetch: self.fetch.clone(),
      inner: self.inner.clone(),
      sharded_fetch_locks: self.sharded_fetch_locks.clone(),
      lifetime: self.lifetime,
      renew_on_access: self.renew_on_access
    }
  }
}

impl<F, Hasher> ResMap<F, Hasher>
  where
    F: Fetch,
    F::Key: Eq + hash::Hash + Clone,
    Hasher: hash::BuildHasher
{
  pub async fn get(&self, key: &F::Key) -> Result<Option<Arc<F::Value>>, F::Error>
    where
      F::Key: 'static,
      F::Value: 'static
  {
    match self._get_if_exists(key).await
    {
      Some(resource) => Ok(Some(resource)),
      None => 
      {
        self.sharded_fetch_locks.lock(key, async {
          match self._get_if_exists(key).await
          {
            Some(resource) => Ok(Some(resource)),
            None => {
              
              let Some(value) = self.fetch
                .fetch(key)
                .await? else { return Ok(None); };

              let resource = Resource { value: Arc::new(value), last_read: AtomicU64::new(self.inner.now()) };
          
              let key_clone = F::Key::clone(key);
              let resource_value = Arc::clone(&resource.value);

              self.inner
                .write()
                .await
                .insert(key_clone, resource);
            
              Ok(Some(resource_value))
            }
          }
        }).await
      }
    }
  }

  pub async fn remove(&self, key: &F::Key) -> Option<Arc<F::Value>>
    where
      F::Key: 'static,
      F::Value: 'static
  {
    self.inner
      .write()
      .await
      .remove(key)
      .map(|resource| resource.get(self.inner.now(), self.renew_on_access))
  }

  pub async fn values(&self) -> Vec<Arc<F::Value>>
    where
      F::Key: 'static,
      F::Value: 'static
  {
    let map_read = self.inner
      .read()
      .await;
    map_read.values()
      .map(|resource| resource.get(self.inner.now(), self.renew_on_access))
      .collect()
  }

  pub async fn keys(&self) -> Vec<F::Key>
    where
      F::Key: 'static,
      F::Value: 'static
  {
    let map_read = self.inner
      .read()
      .await;
    map_read.keys()
      .map(|key| F::Key::clone(key))
      .collect()
  }

  async fn _get_if_exists(&self, key: &F::Key) -> Option<Arc<F::Value>>
    where
      F::Key: 'static,
      F::Value: 'static
  {
    self.inner
      .read()
      .await
      .get(key)
      .filter(|resource| resource.is_valid(self.inner.now(), self.lifetime))
      .map(|resource| resource.get(self.inner.now(), self.renew_on_access))
  }
}

pub struct Builder<F, Hasher = RandomState>
  where
    F: Fetch,
    F::Value: 'static,
    F::Key: Eq + hash::Hash + Clone + 'static,
    Hasher: hash::BuildHasher,
{
  fetch: F,
  lifetime: Duration,
  capacity: usize,
  hasher: Hasher,
  renew_on_access: bool,
  sweep_spawn: SweeperSpawn
}

impl<F> Builder<F>
  where
    F: Fetch,
    F::Value: 'static,
    F::Key: Eq + hash::Hash + Clone + 'static,
{
  pub fn new(fetch: F, lifetime: Duration) -> Self
  {
    Self 
    {
      fetch,
      lifetime,
      capacity: 1,
      hasher: RandomState::new(),
      sweep_spawn: SweeperSpawn::Default,
      renew_on_access: true
    }
  }
}

impl<F, Hasher> Builder<F, Hasher>
  where
    F: Fetch,
    F::Value: 'static,
    F::Key: Eq + hash::Hash + Clone + 'static,
    Hasher: hash::BuildHasher,
{

  pub const fn new_with_hasher(fetch: F, lifetime: Duration, hasher: Hasher) -> Self
  {
    Self 
    {
      fetch,
      lifetime,
      capacity: 1,
      hasher,
      sweep_spawn: SweeperSpawn::Default,
      renew_on_access: true
    }
  }

  pub fn capacity(mut self, capacity: usize) -> Self
  {
    self.capacity = capacity;
    self
  }

  pub fn lifetime(mut self, lifetime: Duration) -> Self
  {
    self.lifetime = lifetime;
    self
  }

  pub fn hasher(mut self, hasher: Hasher) -> Self
  {
    self.hasher = hasher;
    self
  }

  pub fn renew_on_access(mut self, renew: bool) -> Self
  {
    self.renew_on_access = renew;
    self
  }

  pub fn spawning<S>(mut self, spawn: S) -> Self
    where
      S: FnOnce(SweepFuture) -> JoinHandle<()> + Send + Sync + 'static
  {
    self.sweep_spawn = SweeperSpawn::Alternative(Box::new(spawn));
    self
  }

  pub fn build(self) -> ResMap<F, Hasher>
    where
      F::Key: Send + Sync + 'static,
      F::Value: Send + Sync + 'static,
      Hasher: Send + Sync + 'static
  {
    let lifetime = self.lifetime;
    let inner = InnerMap::new(self.capacity, self.hasher);
    
    let map = ResMap
    {
      fetch: self.fetch,
      inner: InnerMap::clone(&inner),
      sharded_fetch_locks: Sharded::new(),
      lifetime: self.lifetime,
      renew_on_access: self.renew_on_access
    };
    
    self.sweep_spawn.run(inner, lifetime);
    map
  }
}