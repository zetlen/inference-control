-- When an administrator last reset the key's limits. Calls that began before it do not count against them,
-- and their records stay.
ALTER TABLE keys ADD COLUMN reset_at timestamptz;
