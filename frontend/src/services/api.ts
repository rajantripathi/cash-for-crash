/**
 * API service for Ghost Network backend
 */

import axios, { AxiosError, AxiosResponse } from 'axios';
import type {
  ClaimScore,
  ClaimDetail,
  ClaimSubmit,
  ClaimListResponse,
  NetworkGraph,
  InvestigationReport,
  HealthResponse,
  ErrorResponse,
} from '@/types';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api/v1';

// Create axios instance
const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

// Request interceptor
api.interceptors.request.use(
  (config) => {
    // Add auth token if available
    const token = sessionStorage.getItem('auth_token') || localStorage.getItem('auth_token');
    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  },
  (error) => {
    return Promise.reject(error);
  }
);

// Response interceptor for error handling
api.interceptors.response.use(
  (response) => response,
  (error: AxiosError<ErrorResponse>) => {
    if (error.response?.data?.detail) {
      throw new Error(error.response.data.detail);
    }
    throw error;
  }
);

/**
 * Claims API
 */
export const claimsApi = {
  /**
   * Score a single claim
   */
  async scoreClaim(claim: ClaimSubmit): Promise<ClaimScore> {
    const response: AxiosResponse<ClaimScore> = await api.post('/claims/score', claim);
    return response.data;
  },

  /**
   * Score multiple claims in batch
   */
  async scoreBatch(claims: ClaimSubmit[]): Promise<Record<string, ClaimScore>> {
    const response: AxiosResponse<Record<string, ClaimScore>> = await api.post(
      '/claims/score/batch',
      { claims }
    );
    return response.data;
  },

  /**
   * Get claim details
   */
  async getClaim(claimId: string): Promise<ClaimDetail> {
    const response: AxiosResponse<ClaimDetail> = await api.get(`/claims/${claimId}`);
    return response.data;
  },

  /**
   * Get network visualization data for a claim
   */
  async getNetwork(claimId: string): Promise<NetworkGraph> {
    const response: AxiosResponse<NetworkGraph> = await api.get(`/claims/${claimId}/network`);
    return response.data;
  },

  /**
   * List claims with pagination
   */
  async listClaims(params?: {
    page?: number;
    page_size?: number;
    risk_level?: string;
    status?: string;
    sort_by?: string;
    order?: 'asc' | 'desc';
  }): Promise<ClaimListResponse> {
    const response: AxiosResponse<ClaimListResponse> = await api.get('/claims', { params });
    return response.data;
  },

  /**
   * Delete a claim
   */
  async deleteClaim(claimId: string): Promise<void> {
    await api.delete(`/claims/${claimId}`);
  },
};

export const authApi = {
  async login(username: string, password: string): Promise<{
    access_token: string;
    refresh_token: string;
    token_type: string;
    expires_in: number;
  }> {
    const response = await api.post('/auth/login', { username, password });
    return response.data;
  },
};

/**
 * Investigation API
 */
export const investigationApi = {
  /**
   * Get investigation report for a claim
   */
  async getReport(claimId: string): Promise<InvestigationReport> {
    const response: AxiosResponse<InvestigationReport> = await api.get(
      `/investigation/${claimId}/report`
    );
    return response.data;
  },

  /**
   * Trigger investigation for a claim
   */
  async startInvestigation(claimId: string): Promise<InvestigationReport> {
    const response: AxiosResponse<InvestigationReport> = await api.post(
      `/investigation/${claimId}/investigate`
    );
    return response.data;
  },
};

/**
 * Health check API
 */
export const healthApi = {
  /**
   * Check API health
   */
  async check(): Promise<HealthResponse> {
    const response: AxiosResponse<HealthResponse> = await api.get('/health');
    return response.data;
  },
};

/**
 * Error handler utility
 */
export const handleApiError = (error: unknown): string => {
  if (axios.isAxiosError(error)) {
    if (error.response?.data?.detail) {
      return error.response.data.detail;
    }
    if (error.message) {
      return error.message;
    }
  }
  if (error instanceof Error) {
    return error.message;
  }
  return 'An unexpected error occurred';
};

export default api;
