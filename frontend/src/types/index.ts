/**
 * Type definitions for Ghost Network frontend
 */

// Risk levels
export type RiskLevel = 'LOW' | 'MEDIUM' | 'HIGH';

// Claim types
export type ClaimType = 'collision' | 'comprehensive' | 'liability' | 'other';

// Claim status
export type ClaimStatus = 'pending' | 'under_review' | 'approved' | 'denied' | 'investigating';

// API response types
export interface ClaimScore {
  claim_id: string;
  fraud_probability: number;
  risk_level: RiskLevel;
  confidence: number;
  primary_factors: string[];
  network_summary: NetworkSummary;
  processing_time_ms: number;
  timestamp: string;
}

export interface NetworkSummary {
  component_size: number;
  neighbor_count: number;
  nodes_by_type: Record<string, number>;
  has_cycles: boolean;
  shared_entities: number;
}

export interface ClaimDetail {
  claim_id: string;
  policy_number: string;
  claim_date: string;
  claim_type: ClaimType;
  status: ClaimStatus;
  amount: number;
  estimated_damage: number;
  driver: DriverInfo;
  vehicle: VehicleInfo;
  location: LocationInfo;
  repair_shop?: RepairShopInfo;
  witnesses: WitnessInfo[];
}

export interface DriverInfo {
  driver_id: string;
  age?: number;
  risk_score?: number;
  claims_count?: number;
}

export interface VehicleInfo {
  vehicle_id: string;
  vin?: string;
  make?: string;
  model?: string;
  year?: number;
  category?: string;
}

export interface LocationInfo {
  location_id?: string;
  latitude?: number;
  longitude?: number;
  geohash?: string;
  city?: string;
  state?: string;
  zip_code?: string;
}

export interface RepairShopInfo {
  shop_id: string;
  name?: string;
  address?: string;
  city?: string;
  state?: string;
  tier?: string;
}

export interface WitnessInfo {
  witness_id: string;
  relationship?: string;
}

export interface ClaimSubmit {
  claim_id: string;
  policy_number: string;
  claim_date: string;
  claim_type: ClaimType;
  amount: number;
  estimated_damage: number;
  driver: {
    age?: number;
    license_number?: string;
  };
  vehicle: {
    vin?: string;
    make?: string;
    model?: string;
    year?: number;
  };
  location: {
    latitude: number;
    longitude: number;
    city?: string;
    state?: string;
  };
  repair_shop?: {
    name?: string;
    address?: string;
  };
  witnesses?: Array<{
    relationship?: string;
  }>;
}

export interface ClaimListResponse {
  claims: ClaimDetail[];
  total: number;
  page: number;
  page_size: number;
}

export interface InvestigationReport {
  claim_id: string;
  fraud_probability: number;
  risk_level: RiskLevel;
  summary: string;
  recommendations: string[];
  priority: string;
  agent_results: {
    network_analyst?: any;
    pattern_matcher?: any;
    evidence_gatherer?: any;
  };
  full_report: string;
  created_at: string;
}

export interface HealthResponse {
  status: string;
  version: string;
  timestamp: string;
}

export interface ErrorResponse {
  detail: string;
  status_code?: number;
}

// Network visualization types
export interface NetworkNode {
  id: string;
  type?: string;
  node_type?: string;
  label?: string;
  original_id?: string;
  data?: Record<string, any>;
}

export interface NetworkEdge {
  id?: string;
  source: string;
  target: string;
  type?: string;
  edge_type?: string;
  label?: string;
}

export interface NetworkGraph {
  nodes: NetworkNode[];
  edges: NetworkEdge[];
}

// Dashboard statistics
export interface DashboardStats {
  total_claims: number;
  high_risk_claims: number;
  medium_risk_claims: number;
  low_risk_claims: number;
  avg_fraud_probability: number;
  recent_claims: ClaimScore[];
}

// Form types
export type FormField = {
  name: string;
  label: string;
  type: 'text' | 'number' | 'date' | 'select' | 'textarea';
  required?: boolean;
  options?: Array<{ value: string; label: string }>;
  placeholder?: string;
  validation?: (value: any) => string | undefined;
};

export type FormData = Record<string, any>;
