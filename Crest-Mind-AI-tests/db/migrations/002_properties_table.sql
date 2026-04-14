-- =============================================================
-- Migration: 002_properties_table.sql
-- Created: 2026-04-13
--
-- This migration creates the properties table to support
-- property-based document filtering and fuzzy matching
-- in the property resolver module.
-- =============================================================

-- Create the properties table if it doesn't exist
CREATE TABLE IF NOT EXISTS properties (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name           TEXT NOT NULL,
    entity_name    TEXT,
    city           TEXT,
    state          TEXT,
    status         TEXT DEFAULT 'active',  -- active | sold | historical | held
    sold_date      DATE,
    is_external    BOOLEAN DEFAULT FALSE,
    created_at     TIMESTAMPTZ DEFAULT now(),
    CONSTRAINT properties_name_unique UNIQUE (name)
);

-- Insert sample properties for demo and testing
-- (idempotent: does nothing if properties already exist)
INSERT INTO properties (name, city, state, status) VALUES
  ('Ollie''s Bargain Outlet', 'Raleigh', 'NC', 'active'),
  ('Akers Center', 'Charlotte', 'NC', 'active'),
  ('Parkplace Plaza', 'Dallas', 'TX', 'active')
ON CONFLICT (name) DO NOTHING;

-- Create index for faster name lookups (used by property_resolver)
CREATE INDEX IF NOT EXISTS idx_properties_name ON properties (name);

-- =============================================================
-- Migration complete.
-- The properties table is now ready for use by the agent.
-- =============================================================
